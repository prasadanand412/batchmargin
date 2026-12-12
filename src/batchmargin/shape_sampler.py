from __future__ import annotations

from collections.abc import Iterable, Iterator
from random import Random

from .shape_plan import VariableBatchPlan


class ShapeBatchSampler:
    """Group dataset indices by tested padded shape for use with DataLoader.

    bucket_shapes gives one planned padded shape per sample, in dataset index
    order. Use a collator that pads to the assigned shape. Each bucket uses
    its verified batch size, and smaller final batches are kept by default.
    """

    def __init__(
        self,
        bucket_shapes: Iterable[tuple[int, ...]],
        plan: VariableBatchPlan,
        *,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        limits = {entry.sample_shape: entry.memory.verified_batch for entry in plan.entries}
        groups: dict[tuple[int, ...], list[int]] = {}
        for index, shape in enumerate(bucket_shapes):
            if shape not in limits:
                raise ValueError(f"Sample {index} has no plan entry for bucket shape {shape}.")
            groups.setdefault(shape, []).append(index)

        self._buckets: list[tuple[list[int], int]] = []
        tails = []
        for shape, indices in groups.items():
            size = limits[shape]
            if type(size) is not int or size < 1:
                raise ValueError(f"Bucket shape {shape} has no verified batch size.")
            self._buckets.append((indices, size))
            remaining = len(indices) % size
            if remaining and not drop_last:
                tails.append((shape, remaining))
        self._short_tails = tuple(tails)
        self._shuffle = shuffle
        self._seed = seed
        self._epoch = 0
        self._drop_last = drop_last

    @property
    def short_tails(self) -> tuple[tuple[tuple[int, ...], int], ...]:
        """Return the bucket shape and real row count of each kept short batch."""
        return self._short_tails

    def set_epoch(self, epoch: int) -> None:
        """Select a reproducible shuffle for this epoch."""
        self._epoch = epoch

    def _slices(self, indices: list[int], size: int) -> Iterator[list[int]]:
        stop = len(indices) - len(indices) % size if self._drop_last else len(indices)
        return (indices[start:start + size] for start in range(0, stop, size))

    def __iter__(self) -> Iterator[list[int]]:
        if not self._shuffle:
            return (batch for indices, size in self._buckets for batch in self._slices(indices, size))

        rng = Random(self._seed + self._epoch)
        batches = []
        for original, size in self._buckets:
            indices = original.copy()
            rng.shuffle(indices)
            batches.extend(self._slices(indices, size))
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return sum(
            len(indices) // size if self._drop_last else (len(indices) + size - 1) // size
            for indices, size in self._buckets
        )
