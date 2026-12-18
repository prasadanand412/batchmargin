from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor
    from torch import device as TorchDevice
    from torch.nn import Module
    from torch.optim import Optimizer

    _Batch = tuple[Tensor, ...]


class _BudgetExceeded(RuntimeError):
    pass


def _target(device: str) -> TorchDevice:
    import torch

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("An available CUDA device is required.")
    return target if target.index is not None else torch.device("cuda", torch.cuda.current_device())


def _validate(tensors: Sequence[Tensor], budget_bytes: int) -> int:
    import torch

    if type(budget_bytes) is not int or budget_bytes < 1:
        raise ValueError("budget_bytes must be a positive integer.")
    if not tensors or any(
        not isinstance(t, torch.Tensor) or t.ndim == 0 or t.requires_grad
        or t.device.type != "cpu" or t.layout != torch.strided for t in tensors
    ):
        raise ValueError("Supply dense CPU tensors without gradients, with samples on the first dimension.")
    size = len(tensors[0])
    if not size or any(len(t) != size for t in tensors):
        raise ValueError("All tensors must have the same nonzero number of samples.")
    return size


@contextmanager
def _memory_cap(budget: int, device: TorchDevice):
    import torch

    if torch.cuda.get_allocator_backend() != "native":
        raise ValueError("The VRAM cap requires the native PyTorch CUDA allocator.")
    if torch.cuda.memory_reserved(device) > budget:
        raise _BudgetExceeded("Existing PyTorch reservations already exceed the budget.")
    previous = torch.cuda.get_per_process_memory_fraction(device)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(previous, budget / total), device)
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(previous, device)


def _validate_batch_order(order, batch_size, size):
    import torch

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if (not isinstance(order, torch.Tensor) or order.device.type != "cpu" or order.dtype != torch.long
            or order.ndim != 1 or not order.numel()):
        raise ValueError("order must be a nonempty one-dimensional CPU torch.long tensor.")
    if int(order.min()) < 0 or int(order.max()) >= size:
        raise ValueError("order contains an out-of-range sample index.")


class ResidentBatches:
    """Dense, device-resident tensors held by the resident_batches context."""

    def __init__(self, tensors: _Batch, size: int, device: TorchDevice, budget_bytes: int):
        self._tensors = tensors
        self._size = size
        self.device = device
        self.budget_bytes = budget_bytes
        self.storage_bytes = sum(t.numel() * t.element_size() for t in tensors)

    def epoch(self, order: Tensor, batch_size: int) -> Iterator[_Batch]:
        """Upload a CPU index order and gather batches, including the short tail."""
        if not self._tensors:
            raise RuntimeError("Use resident batches inside the resident_batches context.")
        _validate_batch_order(order, batch_size, self._size)
        return self._gather(order.to(self.device), batch_size)

    def _gather(self, order: Tensor, batch_size: int) -> Iterator[_Batch]:
        for ids in order.split(batch_size):
            if not self._tensors:
                raise RuntimeError("Use resident batches inside the resident_batches context.")
            yield tuple(t.index_select(0, ids) for t in self._tensors)


@contextmanager
def resident_batches(
    *tensors: Tensor, budget_bytes: int, device: str = "cuda:0",
) -> Iterator[ResidentBatches]:
    """Upload CPU tensors once and cap native PyTorch CUDA allocation in this context.

    The cap applies to the process on the selected device, including the model
    and training work inside the context. Use an exclusive device in the
    process. Direct callers get an error on OOM and should retain their CPU
    inputs for fallback. Do not retain iterators beyond the context.
    """
    import torch

    size = _validate(tensors, budget_bytes)
    target = _target(device)
    payload = sum(t.numel() * t.element_size() for t in tensors)
    with torch.cuda.device(target), _memory_cap(budget_bytes, target):
        if payload + torch.cuda.memory_allocated(target) > budget_bytes:
            raise _BudgetExceeded("Resident tensors and existing live allocations exceed the budget.")
        bank = ResidentBatches(tuple(t.to(target, memory_format=torch.contiguous_format) for t in tensors),
                               size, target, budget_bytes)
        try:
            yield bank
        finally:
            bank._tensors = ()


@dataclass(frozen=True)
class ResidentBatchTrial:
    mode: str
    status: str
    samples_per_second: float | None
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    upload_seconds: float
    seconds_per_epoch: float | None


@dataclass(frozen=True)
class ResidentBatchReport:
    budget_bytes: int
    min_speedup: float
    pinned: tuple[ResidentBatchTrial, ...]
    resident: tuple[ResidentBatchTrial, ...]
    ratios: tuple[float, ...]
    break_even_epochs: tuple[float | None, ...]
    updates_match: bool
    audit_issue: str | None = None

    @property
    def wins(self) -> int:
        return sum(ratio > 1 and ratio >= 1 + self.min_speedup for ratio in self.ratios)

    @property
    def recommends_resident(self) -> bool:
        return (self.updates_match and len(self.ratios) == len(self.pinned) == len(self.resident) >= 3
                and 3 * self.wins >= 2 * len(self.ratios))

    def summary(self) -> str:
        lines = ["Mode | median samples/s | peak allocated / reserved MiB | median bulk upload ms"]
        for rows in (self.pinned, self.resident):
            rates = [row.samples_per_second for row in rows if row.samples_per_second is not None]
            rate = f"{median(rates):.1f}" if rates else "unavailable"
            allocated = max(row.peak_allocated_bytes for row in rows) / 2**20
            reserved = max(row.peak_reserved_bytes for row in rows) / 2**20
            lines.append(f"{rows[0].mode} | {rate} | {allocated:.1f} / {reserved:.1f} | "
                         f"{1000 * median(row.upload_seconds for row in rows):.2f}")
            if any(row.status != "ok" for row in rows):
                lines.append("  Failed trials: " + ", ".join(sorted({row.status for row in rows if row.status != "ok"})))
        if self.ratios:
            lines.append(f"Paired gain {median(self.ratios)-1:+.1%}. "
                         f"{self.wins}/{len(self.ratios)} completed pairs cleared {self.min_speedup:.1%}.")
            times = [epoch for epoch in self.break_even_epochs if epoch is not None]
            if times:
                lines.append(f"Median upload break-even in faster pairs: {median(times):.3f} epochs.")
        lines.append("Training audit matched." if self.updates_match else str(self.audit_issue or "Training audit unavailable."))
        lines.append("Use resident batching." if self.recommends_resident else "Keep the tuned pinned loader.")
        return "\n".join(lines)


def _cpu_snapshot(module, optimizer):
    import torch

    def copy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().to("cpu", copy=True)
        if isinstance(value, dict):
            return {key: copy(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(copy(item) for item in value)
        return value

    return copy(module.state_dict()), copy(optimizer.state_dict())


def tune_resident_batches(
    tensors: Sequence[Tensor],
    make_pinned_loader: Callable[[Sequence[list[int]]], Iterable[_Batch]],
    make_state: Callable[[], tuple[Module, Optimizer]],
    train_step: Callable[[Module, Optimizer, _Batch], None],
    *,
    batch_size: int,
    budget_bytes: int,
    epochs: int = 2,
    repeats: int = 6,
    min_speedup: float = 0.05,
    seed: int = 42,
    device: str = "cuda:0",
) -> ResidentBatchReport:
    """Benchmark resident batching against the caller's tuned pinned loader.

    The loader factory receives batches of indices for warmup then measurement.
    It must yield those raw tensors in order without CPU transforms. Run any
    training transforms inside the shared CUDA train_step. The callback must
    perform the update and use fresh module and optimizer state per trial.

    Every pair shares shuffled orders and initial Torch seeds. Both sides use
    a warmup epoch. A short audit compares CPU batch values, model parameters,
    buffers, and optimizer state. Peak VRAM includes setup, warmup, and timing.
    Only complete paired trials under the cap can justify a recommendation.
    """
    import torch

    data = tuple(tensors)
    size = _validate(data, budget_bytes)
    if type(batch_size) is not int or batch_size < 1 or type(epochs) is not int or epochs < 1:
        raise ValueError("batch_size and epochs must be positive integers.")
    if type(repeats) is not int or repeats < 3:
        raise ValueError("Use at least three paired repeats.")
    if not isfinite(min_speedup) or min_speedup <= 0:
        raise ValueError("min_speedup must be a finite positive fraction.")
    target = _target(device)
    steps_per_epoch = (size + batch_size - 1) // batch_size
    audit_steps = min(8, steps_per_epoch)
    results: dict[str, list[ResidentBatchTrial]] = {"pinned": [], "resident": []}
    audit_issue = None
    audit_states = {}

    def trial(mode, orders, batches, repeat):
        nonlocal audit_issue
        torch.cuda.synchronize(target)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(target)
        upload = 0.
        elapsed = None
        status = "ok"

        def pinned():
            for host in make_pinned_loader(batches):
                if (not isinstance(host, (tuple, list)) or len(host) != len(data)
                        or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or not t.is_pinned()
                               for t in host)):
                    raise ValueError("The tuned loader must yield one pinned CPU tensor for each input tensor.")
                yield tuple(t.to(target, non_blocking=True) for t in host)

        def run(source):
            nonlocal audit_issue
            torch.random.default_generator.manual_seed(seed + repeat)
            torch.cuda.manual_seed(seed + repeat)
            module, optimizer = make_state()
            iterator = iter(source)
            for i in range(steps_per_epoch):
                batch = next(iterator, None)
                if batch is None:
                    raise ValueError("The tuned loader stopped before completing warmup.")
                if repeat == 0 and i < audit_steps:
                    ids = torch.tensor(batches[i])
                    if any(not torch.equal(t.cpu(), raw.index_select(0, ids)) for t, raw in zip(batch, data)):
                        audit_issue = "The pinned loader and supplied tensors do not have matching batch values."
                train_step(module, optimizer, batch)
                if repeat == 0 and i + 1 == audit_steps:
                    audit_states[mode] = _cpu_snapshot(module, optimizer)
            torch.cuda.synchronize(target)
            t0 = perf_counter()
            seen = 0
            for batch in iterator:
                train_step(module, optimizer, batch)
                seen += len(batch[0])
            torch.cuda.synchronize(target)
            if seen != epochs * size:
                raise ValueError("The tuned loader must yield the requested number of samples.")
            return perf_counter() - t0

        try:
            if mode == "pinned":
                with _memory_cap(budget_bytes, target):
                    elapsed = run(pinned())
            else:
                t0 = perf_counter()
                with resident_batches(*data, budget_bytes=budget_bytes, device=str(target)) as bank:
                    torch.cuda.synchronize(target)
                    upload = perf_counter() - t0
                    elapsed = run(batch for order in orders for batch in bank.epoch(order, batch_size))
        except _BudgetExceeded:
            status = "over_budget"
        except torch.cuda.OutOfMemoryError:
            status = "oom"
        peak = torch.cuda.max_memory_reserved(target)
        if status == "ok" and peak > budget_bytes:
            status = "over_budget"
        return ResidentBatchTrial(mode, status, epochs * size / elapsed if status == "ok" else None,
                                  torch.cuda.max_memory_allocated(target), peak, upload,
                                  elapsed / epochs if status == "ok" else None)

    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        for repeat in range(repeats):
            rng = torch.Generator().manual_seed(seed + repeat)
            orders = torch.stack([torch.randperm(size, generator=rng) for _ in range(epochs + 1)])
            batches = [indices.tolist() for order in orders for indices in order.split(batch_size)]
            order = ("pinned", "resident") if repeat % 2 == 0 else ("resident", "pinned")
            for mode in order:
                results[mode].append(trial(mode, orders, batches, repeat))

    updates_match = audit_issue is None and len(audit_states) == 2
    if updates_match:
        try:
            torch.testing.assert_close(audit_states["pinned"], audit_states["resident"], rtol=1e-4, atol=1e-6)
        except AssertionError:
            updates_match = False
            audit_issue = "Model, buffer, or optimizer states differed after matched updates."
    pinned, resident = tuple(results["pinned"]), tuple(results["resident"])
    ratios, break_even = [], []
    for host, gpu in zip(pinned, resident):
        if host.status == gpu.status == "ok":
            saving = host.seconds_per_epoch - gpu.seconds_per_epoch
            ratios.append(gpu.samples_per_second / host.samples_per_second)
            break_even.append(gpu.upload_seconds / saving if saving > 0 else None)
    return ResidentBatchReport(budget_bytes, min_speedup, pinned, resident, tuple(ratios), tuple(break_even),
                               updates_match, audit_issue)
