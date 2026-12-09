import gc
from dataclasses import dataclass
from time import perf_counter
from typing import Callable

from .search import Probe, search_estimate


@dataclass(frozen=True)
class Reading:
    batch: int
    phase: str
    result: Probe
    seconds: float


@dataclass(frozen=True)
class Recommendation:
    device: str
    candidate: int | None
    verified_batch: int | None
    headroom_bytes: int
    readings: tuple[Reading, ...]
    seconds: float


def find_batch_size(
    workload: Callable[[int], None],
    *,
    cap: int,
    headroom: float = 0.15,
    device: str = "cuda:0",
) -> Recommendation:
    """Run a fresh representative workload per probe and reverify the candidate.

    The callback should create and release its own model or disposable state,
    use only the supplied device, and include optimizer initialization if needed.
    The first small probe is logged as warmup and excluded from calibration.
    The peaks are additional bytes above the pre-probe allocator baselines.
    Allocated bytes describe live tensor memory. Reserved bytes drive search
    and verification. These measurements do not capture every external allocation.
    """
    if cap < 1:
        raise ValueError("cap must be at least 1")
    if not 0 <= headroom < 1:
        raise ValueError("headroom must be in [0, 1)")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA-enabled PyTorch in this Python environment.") from exc

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("BatchMargin requires an available CUDA device.")
    readings: list[Reading] = []
    started = perf_counter()

    with torch.cuda.device(target):
        def clear():
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(target)

        clear()
        free_at_start, _ = torch.cuda.mem_get_info(target)
        margin = int(free_at_start * headroom)

        def check(batch: int, phase: str) -> Probe:
            start = perf_counter()
            free_now, _ = torch.cuda.mem_get_info(target)
            budget = max(0, min(free_at_start, free_now) - margin)
            already_reserved = torch.cuda.memory_reserved(target)
            already_allocated = torch.cuda.memory_allocated(target)
            torch.cuda.reset_peak_memory_stats(target)
            try:
                workload(batch)
                torch.cuda.synchronize(target)
                reserved = max(0, torch.cuda.max_memory_reserved(target) - already_reserved)
                allocated = max(0, torch.cuda.max_memory_allocated(target) - already_allocated)
                result = Probe("ok" if reserved <= budget else "over_budget", reserved, budget, allocated)
            except torch.cuda.OutOfMemoryError:
                result = Probe("oom", None, budget)
            finally:
                clear()
            readings.append(Reading(batch, phase, result, perf_counter() - start))
            return result

        check(min(8, cap), "warmup")
        candidate = search_estimate(check, cap)
        verified = None
        if candidate:
            smaller_fits = {
                reading.batch for reading in readings
                if reading.phase != "warmup" and reading.batch < candidate and reading.result.status == "ok"
            }
            for batch in (candidate, *sorted(smaller_fits, reverse=True)):
                if check(batch, "verification").status == "ok":
                    verified = batch
                    break

    return Recommendation(str(target), candidate or None, verified, margin, tuple(readings), perf_counter() - started)
