from __future__ import annotations

import gc
from dataclasses import dataclass
from itertools import islice
from time import perf_counter
from typing import Callable, Iterable, Literal


@dataclass(frozen=True)
class ReplayConfig:
    """Input shape with the batch dimension first, and the requested precision."""

    shape: tuple[int, ...]
    precision: Literal["fp32", "fp16", "bf16"] = "fp32"

    def __post_init__(self):
        if not isinstance(self.shape, tuple) or not self.shape or any(
            type(size) is not int or size < 1 for size in self.shape
        ):
            raise ValueError("shape must be a tuple of positive integers")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be fp32, fp16, or bf16")


@dataclass(frozen=True)
class ReplayAttempt:
    config: ReplayConfig
    status: Literal["ok", "oom"]
    free_before_bytes: int
    peak_reserved_bytes: int
    seconds: float
    oom_message: str | None = None


@dataclass(frozen=True)
class OOMReplayReport:
    device: str
    original: ReplayAttempt
    replays: tuple[ReplayAttempt, ...]

    @property
    def fitted_alternatives(self) -> tuple[ReplayConfig, ...]:
        return tuple(attempt.config for attempt in self.replays if attempt.status == "ok")


def replay_oom(
    workload: Callable[[ReplayConfig], None],
    original: ReplayConfig,
    *,
    alternatives: Iterable[ReplayConfig] | None = None,
    max_replays: int = 4,
    device: str = "cuda:0",
) -> OOMReplayReport:
    """Replay a disposable workload with alternatives after a PyTorch CUDA OOM.

    The callback builds fresh state and uses the requested shape and precision.
    The default alternatives repeatedly halve the batch dimension. Supply an
    explicit list to test precision changes. The report contains metadata and
    measurements, with no input tensors or model state.
    """
    if type(max_replays) is not int or max_replays < 0:
        raise ValueError("max_replays must be a nonnegative integer")
    if alternatives is None:
        batch = original.shape[0]
        candidates = []
        for _ in range(max_replays):
            if batch == 1:
                break
            batch //= 2
            candidates.append(ReplayConfig((batch, *original.shape[1:]), original.precision))
    else:
        candidates = list(islice(alternatives, max_replays + 1))
        if len(candidates) > max_replays:
            raise ValueError("alternatives exceed max_replays")
        if original in candidates or len(set(candidates)) != len(candidates):
            raise ValueError("alternatives must be distinct and exclude the original")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA-enabled PyTorch to replay an OOM.") from exc
    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("OOM replay requires an available CUDA device.")

    with torch.cuda.device(target):
        def attempt(config: ReplayConfig) -> ReplayAttempt:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(target)
            free_before, _ = torch.cuda.mem_get_info(target)
            already_reserved = torch.cuda.memory_reserved(target)
            torch.cuda.reset_peak_memory_stats(target)

            started = perf_counter()
            status: Literal["ok", "oom"] = "ok"
            message = None
            try:
                workload(config)
                torch.cuda.synchronize(target)
            except torch.cuda.OutOfMemoryError as error:
                status = "oom"
                message = str(error)
            finally:
                seconds = perf_counter() - started
                peak = max(0, torch.cuda.max_memory_reserved(target) - already_reserved)
                gc.collect()
                torch.cuda.empty_cache()
            return ReplayAttempt(config, status, free_before, peak, seconds, message)

        first = attempt(original)
        replays = tuple(attempt(config) for config in candidates) if first.status == "oom" else ()

    return OOMReplayReport(str(target), first, replays)
