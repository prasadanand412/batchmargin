from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Literal

from .cuda import Recommendation, find_batch_size
from .oom_replay import ReplayConfig


@dataclass(frozen=True)
class ShapeRecommendation:
    sample_shape: tuple[int, ...]
    memory: Recommendation


@dataclass(frozen=True)
class VariableBatchPlan:
    precision: Literal["fp32", "fp16", "bf16"]
    entries: tuple[ShapeRecommendation, ...]

    def batch_for(self, sample_shape: tuple[int, ...]) -> int | None:
        """Look up a tested shape. Return None if it could not be verified."""
        for entry in self.entries:
            if entry.sample_shape == sample_shape:
                return entry.memory.verified_batch
        raise KeyError(sample_shape)


def plan_variable_batches(
    workload: Callable[[ReplayConfig], None],
    sample_shapes: Iterable[tuple[int, ...]],
    *,
    cap: int,
    precision: Literal["fp32", "fp16", "bf16"] = "fp32",
    headroom: float = 0.15,
    device: str = "cuda:0",
) -> VariableBatchPlan:
    """Verify a separate batch recommendation for each shape without interpolation.

    Shape tuples exclude the batch dimension. The callback gets a full shape,
    including the requested batch dimension, and builds disposable state.
    """
    shapes = tuple(sample_shapes)
    if not shapes:
        raise ValueError("Provide at least one sample shape")
    for shape in shapes:
        if not isinstance(shape, tuple) or not shape:
            raise ValueError("Each sample shape must be a nonempty tuple")
        ReplayConfig((1, *shape), precision)
    if len(set(shapes)) != len(shapes):
        raise ValueError("Sample shapes must be unique")

    entries = []
    for shape in shapes:
        def probe(batch: int):
            workload(ReplayConfig((batch, *shape), precision))

        memory = find_batch_size(probe, cap=cap, headroom=headroom, device=device)
        entries.append(ShapeRecommendation(shape, memory))
    return VariableBatchPlan(precision, tuple(entries))
