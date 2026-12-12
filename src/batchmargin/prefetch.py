from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, TypeVar, cast

if TYPE_CHECKING:
    from torch import device as TorchDevice


_Batch = TypeVar("_Batch")


def prefetch_to_device(
    batches: Iterable[_Batch], device: str | TorchDevice = "cuda:0",
    *, reuse_buffers: bool = False,
) -> Iterator[_Batch]:
    """Yield pinned CPU batches on CUDA, overlapping the next copy with compute.

    Supports tensors inside dicts, lists, tuples and named tuples. Other
    values pass through. Consume each batch on the current CUDA stream before
    advancing the iterator. Keep source tensors immutable while copies may
    still be in flight. The iterator limits staging to one extra GPU batch.

    With reuse_buffers=True, matching contiguous tensors without gradients
    rotate through two slots. Finish enqueueing their forward and backward
    work before advancing. Clone any tensor or view that must outlive the
    current iteration.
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

    def copy_tensor(tensor, consumer, previous=None):
        if tensor.device.type != "cpu" or not tensor.is_pinned():
            raise ValueError("Prefetch input tensors must be on pinned CPU memory. Use DataLoader(pin_memory=True).")
        if previous is None:
            result = tensor.to(target, non_blocking=True)
        else:
            result = previous.copy_(tensor, non_blocking=True)
        result.record_stream(consumer)
        return result

    def copy_into_slot(host_batch, consumer, slot):
        previous_tensors = iter(slot)
        current_tensors = []

        def stage(tensor):
            previous = next(previous_tensors, None)
            reusable = (
                type(tensor) is torch.Tensor and not tensor.requires_grad and tensor.layout == torch.strided
                and tensor.is_contiguous()
            )
            if previous is not None and (
                not reusable or previous.shape != tensor.shape or previous.dtype != tensor.dtype
                or previous.requires_grad or not previous.is_contiguous()
            ):
                previous = None
            result = copy_tensor(tensor, consumer, previous)
            current_tensors.append(result if reusable else None)
            return result

        batch = tree_map(host_batch, stage)
        slot[:] = current_tensors
        return batch

    copy_stream = torch.cuda.Stream(device=target)
    previous_step = None
    slots = ([], []) if reuse_buffers else ()
    for index, host_batch in enumerate(batches):
        consumer = torch.cuda.current_stream(target)
        with torch.cuda.stream(copy_stream):
            if slots:
                batch = copy_into_slot(host_batch, consumer, slots[index % 2])
            else:
                batch = tree_map(host_batch, lambda tensor: copy_tensor(tensor, consumer))
            ready = copy_stream.record_event()

        consumer.wait_event(ready)
        yield cast(_Batch, batch)
        # Before staging again, retire the older step whose slot can be reused.
        if previous_step is not None:
            previous_step.synchronize()
        previous_step = consumer.record_event()
