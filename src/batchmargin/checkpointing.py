from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import gc
from math import isfinite
from statistics import median
from types import MethodType
from typing import TYPE_CHECKING

from .gradient_audit import GradientAudit, audit_gradients
from .one_batch import OneBatchRun
from .throughput import ThroughputTrial, _benchmark_trials

if TYPE_CHECKING:
    from torch import nn


_MIB = 2**20


def _checkpointed_forward(module, *args, **kwargs):
    from torch.utils.checkpoint import checkpoint

    original = module._batchmargin_original_forward
    if not kwargs:
        return checkpoint(original, *args, use_reentrant=False, preserve_rng_state=True)

    def call(*values):
        return original(*values[:len(args)], **dict(zip(kwargs, values[len(args):], strict=True)))

    return checkpoint(call, *args, *kwargs.values(), use_reentrant=False, preserve_rng_state=True)


def checkpoint_blocks(model: nn.Module, blocks: Iterable[str]) -> nn.Module:
    """Enable non-reentrant checkpointing on named, recomputable submodules."""
    names = _block_names(blocks)
    modules = [model.get_submodule(name) for name in names]
    selected = {id(module) for module in modules}
    if len(selected) != len(modules):
        raise ValueError("Checkpoint blocks must refer to distinct modules.")
    for module in modules:
        if any(child is not module and id(child) in selected for child in module.modules()):
            raise ValueError("Checkpoint blocks must not overlap.")
        if hasattr(module, "_batchmargin_original_forward"):
            raise ValueError("A selected block already has BatchMargin checkpointing enabled.")

    for module in modules:
        # deepcopy rebinds both bound methods to the copied module.
        module._batchmargin_original_forward = module.forward
        module.forward = MethodType(_checkpointed_forward, module)
    return model


def _block_names(blocks):
    if isinstance(blocks, str):
        raise ValueError("Pass an iterable of complete block names.")
    names = tuple(blocks)
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Checkpoint blocks must be unique, nonempty module names.")
    return names


@dataclass(frozen=True)
class CheckpointResult:
    name: str
    blocks: tuple[str, ...]
    trials: tuple[ThroughputTrial, ...]
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None
    fits_budget: bool
    gradient_audit: GradientAudit | None
    verification_issue: str | None

    @property
    def gradients_match(self) -> bool:
        return self.gradient_audit is not None and self.gradient_audit.passed and self.verification_issue is None

    @property
    def median_samples_per_second(self) -> float | None:
        rates = [trial.samples_per_second for trial in self.trials if trial.status == "ok"]
        return median(rates) if rates else None


@dataclass(frozen=True)
class CheckpointTuningReport:
    device: str
    budget_bytes: int
    results: tuple[CheckpointResult, ...]
    recommended: CheckpointResult | None
    uses_separate_audit_run: bool = False

    def summary(self) -> str:
        def memory(value):
            return f"{value / _MIB:.1f}" if value is not None else "unavailable"

        lines = [
            f"Checkpoint tuning | reserved VRAM budget {memory(self.budget_bytes)} MiB",
        ]
        if self.uses_separate_audit_run:
            lines.append("Gradient and buffer verification used the separate audit workload.")
        lines.append("Setup | samples/s | peak allocated / reserved MiB | verification")
        for row in self.results:
            rate = row.median_samples_per_second
            rate_text = f"{rate:.1f}" if rate is not None else "unavailable"
            status = "gradients matched" if row.gradients_match else row.verification_issue
            lines.append(
                f"{row.name} | {rate_text} | {memory(row.peak_allocated_bytes)} / "
                f"{memory(row.peak_reserved_bytes)} | {status}"
            )
        if self.recommended is None:
            lines.append("No setup fit the budget and passed verification.")
        else:
            lines.append(f"Recommended: {self.recommended.name}")
        return "\n".join(lines)


def tune_checkpointing(
    make_run: Callable[[], OneBatchRun],
    candidates: Mapping[str, Iterable[str]],
    *,
    batch_size: int,
    budget_bytes: int,
    device: str = "cuda:0",
    warmup_steps: int = 3,
    measured_steps: int = 10,
    repeats: int = 3,
    audit_warmup_steps: int = 2,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    seed: int = 42,
    make_audit_run: Callable[[], OneBatchRun] | None = None,
) -> CheckpointTuningReport:
    """Pick the fastest audited setup below a peak PyTorch reserved-VRAM cap.

    The factory returns fresh, reproducible training state and a scalar loss
    closure for a fixed representative batch. The tuner includes checkpointing
    off. Budget checks cover setup, warmup and measured training on one CUDA
    device. The separate gradient audit checks gradients and registered buffers
    from the same starting state, after optional uncheckpointed warmup.
    Use make_audit_run for a smaller reproducible batch with the same model
    and loss when the uncheckpointed training batch cannot run. Both audit
    paths use that factory. Timing and the VRAM cap still use make_run.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if type(budget_bytes) is not int or budget_bytes < 1:
        raise ValueError("budget_bytes must be a positive integer.")
    if type(audit_warmup_steps) is not int or audit_warmup_steps < 0:
        raise ValueError("audit_warmup_steps must be a nonnegative integer.")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer.")
    if any(type(value) is not int or value < 1 for value in (measured_steps, repeats)):
        raise ValueError("measured_steps and repeats must be positive integers.")
    if "off" in candidates or any(not isinstance(name, str) or not name for name in candidates):
        raise ValueError("Use nonempty setup names and leave 'off' for the baseline.")
    if not all(isfinite(value) and value >= 0 for value in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative.")
    setups = {"off": (), **{name: _block_names(blocks) for name, blocks in candidates.items()}}
    audit_factory = make_run if make_audit_run is None else make_audit_run

    import torch

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Checkpoint tuning requires an available CUDA device.")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    def fresh_run(factory):
        torch.random.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        run = factory()
        if any(tensor.device != target for tensor in (*run.model.parameters(), *run.model.buffers())):
            raise ValueError("Place all model parameters and buffers on the selected CUDA device.")
        run.model.train()
        return run

    def update(run):
        run.model.zero_grad(set_to_none=True)
        run.loss().backward()
        run.optimizer.step()

    peaks = {name: [] for name in setups}

    def factory(name):
        peaks[name].append(None)
        run = fresh_run(make_run)
        if setups[name]:
            checkpoint_blocks(run.model, setups[name])
        calls = 0

        def step():
            nonlocal calls
            update(run)
            calls += 1
            if calls == warmup_steps + measured_steps:
                peaks[name][-1] = (
                    torch.cuda.max_memory_allocated(target), torch.cuda.max_memory_reserved(target),
                )

        return step

    def verify(blocks):
        pending = None
        reference_buffers = {}
        buffer_issue = None

        def warmed_model():
            nonlocal pending
            pending = fresh_run(audit_factory)
            for _ in range(audit_warmup_steps):
                update(pending)
            return pending.model

        def backward(model, selected, reference):
            nonlocal pending, buffer_issue
            run, pending = pending, None
            if selected:
                checkpoint_blocks(model, selected)
            run.loss().backward()
            buffers = {name: value.detach().to("cpu", copy=True) for name, value in model.named_buffers()}
            if reference:
                reference_buffers.update(buffers)
            else:
                try:
                    torch.testing.assert_close(buffers, reference_buffers, rtol=rtol, atol=atol)
                except AssertionError:
                    buffer_issue = "registered buffers differ after backward"

        try:
            audit = audit_gradients(
                warmed_model, lambda model: backward(model, (), True), lambda model: backward(model, blocks, False),
                rtol=rtol, atol=atol, cuda_device=str(target),
            )
        except torch.cuda.OutOfMemoryError:
            return None, "gradient audit ran out of CUDA memory"
        finally:
            pending = None
            # Drop the finished candidate's bound-method cycles before the next GPU audit.
            gc.collect()
            torch.cuda.empty_cache()
        if not audit.passed:
            return audit, "gradient audit failed"
        return audit, buffer_issue

    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        _, trials = _benchmark_trials(
            factory, tuple(setups), lambda _: batch_size, device=str(target),
            warmup_steps=warmup_steps, measured_steps=measured_steps, repeats=repeats,
            budget_bytes=None, headroom_bytes=0, counterbalance=True,
        )
        results = []
        for name, blocks in setups.items():
            rows = tuple(trials[name])
            measured = [
                peak for peak, trial in zip(peaks[name], rows, strict=True)
                if peak is not None and trial.status == "ok"
            ]
            allocated = max((peak[0] for peak in measured), default=None)
            reserved = max((peak[1] for peak in measured), default=None)
            completed = len(measured) == repeats
            fits = completed and reserved is not None and reserved <= budget_bytes
            if fits:
                audit, issue = verify(blocks)
            else:
                audit = None
                issue = "over reserved VRAM budget" if completed else "timing trial ran out of CUDA memory"
            results.append(CheckpointResult(name, blocks, rows, allocated, reserved, fits, audit, issue))

    eligible = [row for row in results if row.fits_budget and row.gradients_match]
    recommendation = max(eligible, key=lambda row: row.median_samples_per_second, default=None)
    return CheckpointTuningReport(str(target), budget_bytes, tuple(results), recommendation,
                                  uses_separate_audit_run=make_audit_run is not None)
