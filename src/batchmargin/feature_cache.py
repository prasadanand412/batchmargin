from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

from .resident import _target, _validate_batch_order

if TYPE_CHECKING:
    from torch import Tensor, device as TorchDevice
    from torch.nn import Module

_Batch = TypeVar("_Batch")


@dataclass(frozen=True)
class FrozenFeatureCache:
    """A fixed set of feature rows and their aligned targets."""

    _features: Tensor
    _targets: Tensor

    def __len__(self) -> int:
        return len(self._features)

    @property
    def device(self) -> TorchDevice:
        return self._features.device

    @property
    def storage_bytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in (self._features, self._targets))

    def epoch(self, order: Tensor, batch_size: int) -> Iterator[tuple[Tensor, Tensor]]:
        """Gather independent batches in the given CPU index order, including the tail."""
        _validate_batch_order(order, batch_size, len(self))
        return self._gather(order.to(self.device, copy=True), batch_size)

    def _gather(self, order, batch_size):
        for indices in order.split(batch_size):
            yield self._features.index_select(0, indices), self._targets.index_select(0, indices)


def cache_frozen_features(
    backbone: Module,
    batches: Iterable[tuple[_Batch, Tensor]],
    encode: Callable[[Module, _Batch], Tensor],
    *,
    num_samples: int,
    max_bytes: int,
    device: str = "cpu",
    pin_memory: bool = False,
) -> FrozenFeatureCache:
    """Encode fixed inputs once using a frozen eval-mode backbone.

    Each input batch pairs the encoder input with a target tensor. Both the
    encoder output and targets need a leading sample axis and a consistent
    shape and dtype across batches. Callers supply deterministic inputs in
    the order they intend the cache rows to represent.

    The cap covers stored features and targets on CPU or CUDA. Encoding
    temporaries, allocator reservations and gathered training batches are
    outside it. An oversized cache raises MemoryError before allocation.
    The result keeps no reference to the backbone or input batches.
    """
    import torch

    if type(num_samples) is not int or num_samples < 1:
        raise ValueError("num_samples must be a positive integer.")
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a nonnegative integer.")
    if any(module.training for module in backbone.modules()) or any(
        param.requires_grad for param in backbone.parameters()
    ):
        raise ValueError("Use a frozen backbone in eval mode.")
    target = torch.device(device)
    if target.type == "cuda":
        target = _target(device)
    elif target.type != "cpu":
        raise ValueError("Feature cache storage must be on CPU or CUDA.")
    else:
        target = torch.device("cpu")
    if pin_memory and (target.type != "cpu" or not torch.cuda.is_available()):
        raise ValueError("pin_memory requires CPU storage and an available CUDA device.")

    storage = None
    offset = 0
    # Allocate ordinary tensors even when the caller wraps extraction in inference_mode.
    with torch.inference_mode(False), torch.no_grad():
        for inputs, targets in batches:
            features = encode(backbone, inputs)
            values = (features, targets)
            if any(not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                   or tensor.is_quantized or tensor.ndim == 0 or not tensor.numel() for tensor in values):
                raise ValueError("Encoder features and targets must be nonempty dense tensors with a sample axis.")
            rows = features.shape[0]
            end = offset + rows
            if rows != targets.shape[0] or end > num_samples:
                raise ValueError("Feature rows and targets must align with num_samples.")
            if storage is None:
                payload = num_samples * sum(tensor[0].numel() * tensor.element_size() for tensor in values)
                if payload > max_bytes:
                    raise MemoryError(f"Feature cache needs {payload:,} bytes, above the {max_bytes:,}-byte cap.")
                storage = tuple(
                    torch.empty((num_samples, *tensor.shape[1:]), dtype=tensor.dtype,
                                device=target, pin_memory=pin_memory)
                    for tensor in values
                )
            for destination, source in zip(storage, values, strict=True):
                if source.dtype != destination.dtype or source.shape[1:] != destination.shape[1:]:
                    raise ValueError("Feature and target shapes and dtypes must stay fixed across batches.")
                destination[offset:end].copy_(source)
            offset = end
            del features, values, source

    if storage is None or offset != num_samples:
        raise ValueError(f"Expected {num_samples} samples and received {offset}.")
    return FrozenFeatureCache(*storage)
