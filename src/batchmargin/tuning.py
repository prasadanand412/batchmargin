from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable, TypeVar

from .dataloader import LoaderConfig
from .preflight import PreflightReport, PreflightWorkload, run_preflight

if TYPE_CHECKING:
    from torch import Tensor, nn
    from torch.optim import Optimizer
    from torch.utils.data import Dataset


Batch = TypeVar("Batch")


def tune(
    make_state: Callable[[], tuple[nn.Module, Optimizer]],
    dataset: Dataset,
    loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    *,
    collate_fn: Callable[[list], Batch] | None = None,
    batch_loss: Callable[[nn.Module, Batch], Tensor] | None = None,
    train_step: Callable[[nn.Module, Optimizer, Batch], None] | None = None,
    batch_sizes: Iterable[int] = (8, 16, 32, 64),
    loader_configs: Iterable[LoaderConfig] = (LoaderConfig(0), LoaderConfig(0, True)),
    cap: int | None = None,
    device: str = "cuda:0",
    check_batch_size: int = 16,
    check_steps: int = 20,
    probe_steps: int = 3,
    warmup_steps: int = 3,
    measured_steps: int = 10,
    repeats: int = 3,
    headroom: float = 0.15,
    verify_steps: int = 0,
) -> PreflightReport:
    """Check and tune an indexable supervised dataset.

    Use loss_fn for tensor pairs, or batch_loss for other batch layouts. A
    custom batch_loss or train_step handles its own device transfer and
    precision. The one-batch check always uses the loss and a standard
    optimizer step. Its starting size is capped by cap, and it retries
    smaller batches on CUDA OOM. The factory creates fresh state for each trial.
    """
    if (loss_fn is None) == (batch_loss is None):
        raise ValueError("Supply exactly one of loss_fn or batch_loss.")
    try:
        from torch import Tensor
        from torch.utils.data import DataLoader, IterableDataset, default_collate
    except ImportError as exc:
        raise RuntimeError("Install PyTorch before running tune().") from exc

    if isinstance(dataset, IterableDataset):
        raise ValueError("tune() requires an indexable dataset with a length.")
    length = len(dataset)
    sizes = tuple(batch_sizes)
    if not sizes or any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError("batch_sizes must contain positive integers.")
    limit = max(sizes) if cap is None else cap
    if type(check_batch_size) is not int or check_batch_size < 1:
        raise ValueError("check_batch_size must be a positive integer")
    if not 1 <= limit <= length:
        raise ValueError("The dataset must contain enough examples for cap.")
    largest_candidate = max(sizes)
    required_examples = largest_candidate * (warmup_steps + measured_steps)
    if length < required_examples:
        raise ValueError(
            f"The dataset has {length} examples but needs {required_examples} for full DataLoader "
            f"trials at batch size {largest_candidate}. Reduce candidate sizes or timing steps."
        )

    collate = default_collate if collate_fn is None else collate_fn

    def make_batch(size):
        return collate([dataset[index] for index in range(size)])

    def tensor_pair_loss(model, batch):
        if not isinstance(batch, (tuple, list)) or len(batch) != 2 or not all(isinstance(item, Tensor) for item in batch):
            raise ValueError("tune() expects examples that collate into an input tensor and a target tensor.")
        inputs, targets = batch
        return loss_fn(model(inputs.to(device, non_blocking=True)), targets.to(device, non_blocking=True))

    def make_loader(size, config):
        return DataLoader(
            dataset, batch_size=size, num_workers=config.num_workers,
            pin_memory=config.pin_memory, drop_last=True, collate_fn=collate,
        )

    workload = PreflightWorkload.from_training(
        make_state=make_state, make_batch=make_batch,
        loss=tensor_pair_loss if batch_loss is None else batch_loss, make_loader=make_loader,
        check_batch_size=check_batch_size, train_step=train_step,
    )
    return run_preflight(
        workload, sizes, loader_configs, cap=limit, device=device, headroom=headroom,
        check_steps=check_steps, probe_steps=probe_steps, warmup_steps=warmup_steps,
        measured_steps=measured_steps, repeats=repeats, verify_steps=verify_steps,
    )
