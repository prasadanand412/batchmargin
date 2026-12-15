from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Callable

from .one_batch import OneBatchRun


@dataclass(frozen=True)
class KnownStorage:
    parameters_bytes: int = 0
    buffers_bytes: int = 0
    gradients_bytes: int = 0
    optimizer_bytes: int = 0


@dataclass(frozen=True)
class MemoryPhase:
    step: int
    name: str
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    allocated_after_bytes: int
    storage_after: KnownStorage | None
    oom: bool = False

    @property
    def unattributed_after_bytes(self) -> int | None:
        known = self.storage_after
        if known is None:
            return None
        remainder = self.allocated_after_bytes - (
            known.parameters_bytes + known.buffers_bytes + known.gradients_bytes + known.optimizer_bytes
        )
        return remainder if remainder >= 0 else None


@dataclass(frozen=True)
class TrainingMemoryProfile:
    device: str
    phases: tuple[MemoryPhase, ...]
    oom_message: str | None = None

    @property
    def peak_phase(self) -> MemoryPhase:
        return max(self.phases, key=lambda phase: phase.peak_allocated_bytes)

    def summary(self) -> str:
        peak = self.peak_phase
        where = peak.name if peak.step == 0 else f"{peak.name} (step {peak.step})"
        lines = [
            f"Peak allocated: {peak.peak_allocated_bytes / 1024**2:.2f} MiB during {where}.",
        ]
        if self.oom_message is not None:
            lines.append(f"CUDA OOM during {self.phases[-1].name}; peaks cover successful allocations only.")
        if peak.storage_after is not None:
            storage = peak.storage_after
            lines.append(
                "Known storage after that phase: "
                f"parameters {storage.parameters_bytes / 1024**2:.2f} MiB, "
                f"buffers {storage.buffers_bytes / 1024**2:.2f} MiB, "
                f"gradients {storage.gradients_bytes / 1024**2:.2f} MiB, "
                f"optimizer {storage.optimizer_bytes / 1024**2:.2f} MiB."
            )
        residual = peak.unattributed_after_bytes
        if residual is not None:
            lines.append(f"Unattributed after the phase: {residual / 1024**2:.2f} MiB.")
        return "\n".join(lines)


def _storage_counter(torch, target):
    shared_storages: set[int] = set()
    containers: set[int] = set()

    def count(value):
        if isinstance(value, torch.Tensor):
            if value.device != target or value.layout != torch.strided:
                return 0
            storage = value.untyped_storage()
            pointer = storage.data_ptr()
            if pointer in shared_storages:
                return 0
            shared_storages.add(pointer)
            return storage.nbytes()
        if isinstance(value, (Mapping, list, tuple)):
            if id(value) in containers:
                return 0
            containers.add(id(value))
            items = value.values() if isinstance(value, Mapping) else value
            return sum(count(item) for item in items)
        return 0

    return count


def _known_storage(run, torch, target):
    count = _storage_counter(torch, target)
    return KnownStorage(
        sum(count(parameter) for parameter in run.model.parameters()),
        sum(count(buffer) for buffer in run.model.buffers()),
        sum(count(parameter.grad) for parameter in run.model.parameters()),
        count(run.optimizer.state),
    )


def profile_training_memory(
    make_run: Callable[[], OneBatchRun], *, steps: int = 2, device: str = "cuda:0",
) -> TrainingMemoryProfile:
    """Measure synchronized CUDA phase peaks for a disposable, standard training step.

    Measurements are process-wide PyTorch allocator totals for the selected
    device. Known dense storage is counted at phase boundaries and deduplicated
    across categories. Inputs, activations, external allocations, and workspace
    costs are not attributed. Run without other work on that device.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA-enabled PyTorch to profile training memory.") from exc
    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Training memory profiling requires an available CUDA device.")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    phases: list[MemoryPhase] = []
    run = None
    message = None

    def measure(step, name, operation):
        nonlocal message
        torch.cuda.synchronize(target)
        torch.cuda.reset_peak_memory_stats(target)
        try:
            value = operation()
            torch.cuda.synchronize(target)
        except torch.cuda.OutOfMemoryError as error:
            message = str(error)
            value = None
        after = torch.cuda.memory_allocated(target)
        phases.append(MemoryPhase(
            step, name, torch.cuda.max_memory_allocated(target),
            torch.cuda.max_memory_reserved(target), after,
            _known_storage(run, torch, target) if run is not None and message is None else None,
            message is not None,
        ))
        return value

    def setup():
        fresh = make_run()
        devices = {parameter.device for parameter in fresh.model.parameters()}
        if devices != {target}:
            raise ValueError("Place all model parameters on the selected CUDA device.")
        fresh.model.train()
        return fresh

    def zero_grad():
        run.optimizer.zero_grad(set_to_none=True)
        run.model.zero_grad(set_to_none=True)

    with torch.cuda.device(target), torch.enable_grad():
        run = measure(0, "setup", setup)
        if message is None:
            phases[0] = replace(phases[0], storage_after=_known_storage(run, torch, target))
            for index in range(1, steps + 1):
                measure(index, "zero_grad", zero_grad)
                if message is not None:
                    break
                loss = measure(index, "forward", run.loss)
                if message is not None:
                    break
                if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                    raise ValueError("The loss closure must return a scalar tensor.")
                measure(index, "backward", loss.backward)
                del loss
                if message is not None:
                    break
                measure(index, "optimizer", run.optimizer.step)
                if message is not None:
                    break
    return TrainingMemoryProfile(str(target), tuple(phases), message)
