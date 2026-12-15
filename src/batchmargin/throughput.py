from __future__ import annotations

from contextlib import nullcontext
import gc
from dataclasses import dataclass
from statistics import median
from time import perf_counter
from typing import Callable, ContextManager, Hashable, Iterable, Literal, TypeVar


_Candidate = TypeVar("_Candidate", bound=Hashable)


class _ReservedBudgetExceeded(Exception):
    def __init__(self, reserved_bytes: int, budget_bytes: int):
        super().__init__(reserved_bytes, budget_bytes)
        self.reserved_bytes = reserved_bytes
        self.budget_bytes = budget_bytes


class _TrialUnavailable(Exception):
    pass


@dataclass(frozen=True)
class ThroughputTrial:
    batch_size: int
    repeat: int
    status: Literal["ok", "oom", "over_budget", "unavailable"]
    seconds: float | None
    samples_per_second: float | None
    peak_reserved_bytes: int | None
    budget_bytes: int | None = None


@dataclass(frozen=True)
class BatchThroughput:
    batch_size: int
    trials: tuple[ThroughputTrial, ...]

    @property
    def median_samples_per_second(self) -> float | None:
        values = [trial.samples_per_second for trial in self.trials if trial.samples_per_second is not None]
        return median(values) if values else None


@dataclass(frozen=True)
class ThroughputReport:
    device: str
    batches: tuple[BatchThroughput, ...]

    @property
    def best_batch(self) -> int | None:
        """Return the fastest median among sizes that completed every trial within budget."""
        scores = []
        for batch in self.batches:
            rate = batch.median_samples_per_second
            if rate is not None and all(trial.status == "ok" for trial in batch.trials):
                scores.append((rate, -batch.batch_size))
        return -max(scores)[1] if scores else None


def benchmark_throughput(
    make_step: Callable[[int], Callable[[], None]],
    batch_sizes: Iterable[int],
    *,
    device: str = "cuda:0",
    warmup_steps: int = 3,
    measured_steps: int = 10,
    repeats: int = 3,
    budget_bytes: int | None = None,
    headroom_bytes: int = 0,
) -> ThroughputReport:
    """Compare CUDA step throughput with fresh state for every trial.

    The factory receives the batch size and returns a callback that processes
    exactly that many samples per call on the selected device. Setup and warmup
    are outside the timer. Peak additional reserved VRAM includes both.
    When a budget or headroom is supplied, each trial is capped by both the
    optional budget and current free VRAM minus the requested headroom.
    """
    sizes = tuple(batch_sizes)
    if not sizes or any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError("batch_sizes must contain positive integers")
    if len(set(sizes)) != len(sizes):
        raise ValueError("batch_sizes must be unique")
    target, results = _benchmark_trials(
        make_step, sizes, lambda size: size, device=device, warmup_steps=warmup_steps,
        measured_steps=measured_steps, repeats=repeats, budget_bytes=budget_bytes,
        headroom_bytes=headroom_bytes,
    )
    return ThroughputReport(target, tuple(BatchThroughput(size, tuple(results[size])) for size in sizes))


def _benchmark_trials(
    make_step: Callable[[_Candidate], Callable[[], None]],
    candidates: tuple[_Candidate, ...],
    batch_for: Callable[[_Candidate], int],
    *,
    device: str,
    warmup_steps: int,
    measured_steps: int,
    repeats: int,
    budget_bytes: int | None,
    headroom_bytes: int,
    counterbalance: bool = False,
    clear_before: bool = True,
    trial_context: Callable[[_Candidate], ContextManager] | None = None,
) -> tuple[str, dict[_Candidate, list[ThroughputTrial]]]:
    """Run one CUDA session for an ordered set of trial candidates."""
    if warmup_steps < 0 or measured_steps < 1 or repeats < 1:
        raise ValueError("Use nonnegative warmup_steps and positive measured_steps and repeats")
    if budget_bytes is not None and (type(budget_bytes) is not int or budget_bytes < 0):
        raise ValueError("budget_bytes must be a nonnegative integer")
    if type(headroom_bytes) is not int or headroom_bytes < 0:
        raise ValueError("headroom_bytes must be a nonnegative integer")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA-enabled PyTorch in this Python environment.") from exc

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Throughput benchmarking requires an available CUDA device.")
    results: dict[_Candidate, list[ThroughputTrial]] = {candidate: [] for candidate in candidates}

    with torch.cuda.device(target):
        def clear():
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(target)

        if clear_before:
            clear()
        for repeat in range(1, repeats + 1):
            turn = (repeat - 1) // 2 if counterbalance else repeat - 1
            offset = turn % len(candidates)
            order = candidates[offset:] + candidates[:offset]
            if counterbalance and repeat % 2 == 0:
                order = order[::-1]
            for candidate in order:
                size = batch_for(candidate)
                trial_budget = None
                if budget_bytes is not None or headroom_bytes:
                    free_now, _ = torch.cuda.mem_get_info(target)
                    trial_budget = max(0, free_now - headroom_bytes)
                    if budget_bytes is not None:
                        trial_budget = min(budget_bytes, trial_budget)
                already_reserved = torch.cuda.memory_reserved(target)
                torch.cuda.reset_peak_memory_stats(target)
                step = None
                try:
                    with trial_context(candidate) if trial_context is not None else nullcontext():
                        step = make_step(candidate)
                        for _ in range(warmup_steps):
                            step()
                        torch.cuda.synchronize(target)
                        started = perf_counter()
                        for _ in range(measured_steps):
                            step()
                        torch.cuda.synchronize(target)
                        elapsed = perf_counter() - started
                        reserved = max(0, torch.cuda.max_memory_reserved(target) - already_reserved)
                        status = "over_budget" if trial_budget is not None and reserved > trial_budget else "ok"
                        trial = ThroughputTrial(
                            size, repeat, status, elapsed, size * measured_steps / elapsed, reserved, trial_budget
                        )
                except _ReservedBudgetExceeded as exc:
                    trial = ThroughputTrial(size, repeat, "over_budget", None, None,
                                            exc.reserved_bytes, exc.budget_bytes)
                except _TrialUnavailable:
                    trial = ThroughputTrial(size, repeat, "unavailable", None, None, None, trial_budget)
                except torch.cuda.OutOfMemoryError:
                    trial = ThroughputTrial(size, repeat, "oom", None, None, None, trial_budget)
                finally:
                    step = None
                    clear()
                results[candidate].append(trial)

    return str(target), results
