from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, TypeVar, cast

if TYPE_CHECKING:
    from torch import device as TorchDevice


_Batch = TypeVar("_Batch")


def prefetch_to_device(
    batches: Iterable[_Batch], device: str | TorchDevice = "cuda:0",
) -> Iterator[_Batch]:
    """Yield pinned CPU batches on CUDA, overlapping the next copy with compute.

    Supports tensors inside dicts, lists, tuples and named tuples. Other
    values pass through. Consume each batch on the current CUDA stream before
    advancing the iterator. Keep source tensors immutable while copies may
    still be in flight. The iterator limits staging to one extra GPU batch.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA-enabled PyTorch before prefetching batches.") from exc

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Batch prefetching requires an available CUDA device.")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    def tree_map(value, transform):
        if isinstance(value, torch.Tensor):
            return transform(value)
        if isinstance(value, dict):
            return {key: tree_map(item, transform) for key, item in value.items()}
        if isinstance(value, list):
            return [tree_map(item, transform) for item in value]
        if isinstance(value, tuple):
            items = tuple(tree_map(item, transform) for item in value)
            return type(value)(*items) if hasattr(value, "_fields") else items
        return value

    def copy_tensor(tensor, consumer):
        if tensor.device.type != "cpu" or not tensor.is_pinned():
            raise ValueError("Prefetch input tensors must be on pinned CPU memory. Use DataLoader(pin_memory=True).")
        result = tensor.to(target, non_blocking=True)
        result.record_stream(consumer)
        return result

    copy_stream = torch.cuda.Stream(device=target)
    previous_step = None
    for host_batch in batches:
        consumer = torch.cuda.current_stream(target)
        with torch.cuda.stream(copy_stream):
            batch = tree_map(host_batch, lambda tensor: copy_tensor(tensor, consumer))
            ready = copy_stream.record_event()

        consumer.wait_event(ready)
        yield cast(_Batch, batch)
        # Wait for the older step, leaving the latest step free to overlap the next copy.
        if previous_step is not None:
            previous_step.synchronize()
        previous_step = consumer.record_event()
