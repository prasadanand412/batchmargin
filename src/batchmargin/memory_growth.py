from __future__ import annotations

import gc
from dataclasses import dataclass
from statistics import median
from typing import Callable, Literal


@dataclass(frozen=True)
class MemorySample:
    step: int
    allocated_bytes: int
    reserved_bytes: int


@dataclass(frozen=True)
class MemoryGrowthReport:
    device: str
    samples: tuple[MemorySample, ...]
    status: Literal["sustained_growth", "no_sustained_growth", "oom"]

    @property
    def allocated_growth_bytes(self) -> int | None:
        if not self.samples:
            return None
        return self.samples[-1].allocated_bytes - self.samples[0].allocated_bytes

    @property
    def reserved_growth_bytes(self) -> int | None:
        if not self.samples:
            return None
        return self.samples[-1].reserved_bytes - self.samples[0].reserved_bytes


def check_memory_growth(
    make_step: Callable[[], Callable[[], None]],
    *,
    device: str = "cuda:0",
    warmup_steps: int = 3,
    measured_steps: int = 30,
    min_growth_bytes: int = 8 * 1024**2,
) -> MemoryGrowthReport:
    """Check for sustained live PyTorch CUDA allocation growth on a fixed workload.

    The factory provides disposable state and returns a repeatable step using
    batches of the same shape. The initial reading follows warmup. Every measured
    step synchronizes before sampling. Reserved memory is reported separately.
    """
    if warmup_steps < 0 or measured_steps < 6 or min_growth_bytes < 1:
        raise ValueError("Use nonnegative warmup, at least six measured steps, and a positive growth threshold.")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA-enabled PyTorch to check memory growth.") from exc

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Checking memory growth requires an available CUDA device.")

    samples: list[MemorySample] = []
    status: Literal["sustained_growth", "no_sustained_growth", "oom"] = "no_sustained_growth"
    with torch.cuda.device(target):
        def sample(index: int):
            torch.cuda.synchronize(target)
            samples.append(MemorySample(index, torch.cuda.memory_allocated(target), torch.cuda.memory_reserved(target)))

        step = None
        try:
            step = make_step()
            for _ in range(warmup_steps):
                step()
            sample(0)
            for index in range(1, measured_steps + 1):
                step()
                sample(index)
        except torch.cuda.OutOfMemoryError:
            status = "oom"
        finally:
            step = None
            gc.collect()
            torch.cuda.empty_cache()

    if status != "oom" and _shows_growth(samples[1:], min_growth_bytes):
        status = "sustained_growth"
    return MemoryGrowthReport(str(target), tuple(samples), status)


def _shows_growth(samples: list[MemorySample], threshold: int) -> bool:
    # Compare three windows to avoid classifying a single persistent jump as growth.
    third = len(samples) // 3
    allocated = [sample.allocated_bytes for sample in samples]
    start = median(allocated[:third])
    middle = median(allocated[third:-third])
    end = median(allocated[-third:])
    return end - start >= threshold and middle - start >= threshold / 4 and end - middle >= threshold / 4
