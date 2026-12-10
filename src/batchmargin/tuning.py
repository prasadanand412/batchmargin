from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable

from .dataloader import LoaderConfig
from .preflight import PreflightReport, PreflightWorkload, run_preflight

if TYPE_CHECKING:
    from torch import Tensor, nn
    from torch.optim import Optimizer
    from torch.utils.data import Dataset


def tune(
    make_state: Callable[[], tuple[nn.Module, Optimizer]],
    dataset: Dataset[tuple[Tensor, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    *,
    batch_sizes: Iterable[int] = (8, 16, 32, 64),
    loader_configs: Iterable[LoaderConfig] = (LoaderConfig(0), LoaderConfig(0, True)),
    cap: int | None = None,
    device: str = "cuda:0",
    check_batch_size: int = 16,
    check_steps: int = 20,
    probe_steps: int = 3,
    warmup_steps: int = 2,
    measured_steps: int = 4,
    repeats: int = 3,
    headroom: float = 0.15,
    verify_steps: int = 0,
) -> PreflightReport:
    """Check and tune a map-style supervised dataset yielding input/target tensors.

    The factory creates a fresh model on device and its optimizer for each trial.
    The memory and training-step probes use the first examples in the dataset.
    Use run_preflight to supply custom batching, collation, or training steps.
    """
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
    if not 1 <= check_batch_size <= length or not 1 <= limit <= length:
        raise ValueError("The dataset must contain enough examples for check_batch_size and cap.")

    def make_batch(size):
        return default_collate([dataset[index] for index in range(size)])

    def loss(model, batch):
        if not isinstance(batch, (tuple, list)) or len(batch) != 2 or not all(isinstance(item, Tensor) for item in batch):
            raise ValueError("tune() expects examples that collate into an input tensor and a target tensor.")
        inputs, targets = batch
        return loss_fn(model(inputs.to(device, non_blocking=True)), targets.to(device, non_blocking=True))

    def make_loader(size, config):
        if length // size < warmup_steps + measured_steps:
            raise ValueError("The dataset is too short for full loader trials at this batch size.")
        return DataLoader(
            dataset, batch_size=size, num_workers=config.num_workers,
            pin_memory=config.pin_memory, drop_last=True,
        )

    workload = PreflightWorkload.from_training(
        make_state=make_state, make_batch=make_batch, loss=loss, make_loader=make_loader,
        check_batch_size=check_batch_size,
    )
    return run_preflight(
        workload, sizes, loader_configs, cap=limit, device=device, headroom=headroom,
        check_steps=check_steps, probe_steps=probe_steps, warmup_steps=warmup_steps,
        measured_steps=measured_steps, repeats=repeats, verify_steps=verify_steps,
    )
