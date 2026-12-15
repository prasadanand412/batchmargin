from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .oom_replay import ReplayConfig
from .shape_plan import VariableBatchPlan
from .tail_padding import VerifiedTailPadding, _TailVerificationFailed, verify_tail_padding

if TYPE_CHECKING:
    from torch import Tensor
    from torch import device as TorchDevice

    _Batch = tuple[Tensor, Tensor]
    _TrialFactory = Callable[[], tuple[Iterable[_Batch], Callable[[Tensor, Tensor], None]]]


@dataclass(frozen=True)
class TailMemoryStep:
    batch_index: int
    shape: tuple[int, ...]
    real_rows: int
    reserved_before_bytes: int
    peak_reserved_bytes: int
    peak_allocated_bytes: int
    oom: bool = False

    @property
    def dummy_rows(self) -> int:
        return self.shape[0] - self.real_rows


@dataclass(frozen=True)
class TailBatchTrace:
    setup_peak_reserved_bytes: int
    steps: tuple[TailMemoryStep, ...]

    def first_over_budget(self, budget_bytes: int) -> TailMemoryStep | None:
        return next((step for step in self.steps if step.oom or step.peak_reserved_bytes > budget_bytes), None)

    @property
    def peak_reserved_bytes(self) -> int:
        return max(self.setup_peak_reserved_bytes, max((step.peak_reserved_bytes for step in self.steps), default=0))


@dataclass(frozen=True)
class TailPaddingDiagnosis:
    budget_bytes: int
    baseline: TailBatchTrace
    replay: TailBatchTrace | None = None
    verified_padding: VerifiedTailPadding | None = None
    issue: str | None = None

    @property
    def first_spike(self) -> TailMemoryStep | None:
        if self.baseline.setup_peak_reserved_bytes > self.budget_bytes:
            return None
        return self.baseline.first_over_budget(self.budget_bytes)

    @property
    def replacement(self) -> TailMemoryStep | None:
        spike = self.first_spike
        if spike is None or self.replay is None or len(self.replay.steps) < spike.batch_index:
            return None
        return self.replay.steps[spike.batch_index - 1]

    @property
    def padding_passed(self) -> bool:
        return (self.replacement is not None and self.replay is not None
                and self.replay.peak_reserved_bytes <= self.budget_bytes
                and self.replay.first_over_budget(self.budget_bytes) is None)

    def summary(self) -> str:
        def mib(value: int) -> str:
            return f"{value / 2**20:.1f} MiB"

        lines = [f"Reserved VRAM budget {mib(self.budget_bytes)}"]
        spike = self.first_spike
        if spike is None and self.issue is None:
            lines.append(f"No batch exceeded the budget. Peak {mib(self.baseline.peak_reserved_bytes)}.")
        if spike is not None:
            detail = "ran out of CUDA memory" if spike.oom else "exceeded the budget"
            lines.append(f"Batch {spike.batch_index} {spike.shape} {detail}. Reserved VRAM rose from "
                         f"{mib(spike.reserved_before_bytes)} to {mib(spike.peak_reserved_bytes)}.")
        if self.verified_padding is not None:
            choice = self.verified_padding.decisions[0]
            lines.append(f"Isolated probe passed with {choice.padded_rows} rows "
                         f"({choice.padded_rows - choice.real_rows} masked).")
        if self.replacement is not None:
            lines.append(f"Padded replay batch {self.replacement.batch_index} peak "
                         f"{mib(self.replacement.peak_reserved_bytes)} reserved.")
        if self.padding_passed:
            lines.append(f"Padded replay stayed within budget. Peak {mib(self.replay.peak_reserved_bytes)}.")
        if self.issue is not None:
            lines.append(self.issue)
        return "\n".join(lines)


def _trace_batches(
    make_trial: _TrialFactory,
    device: TorchDevice,
    padding: VerifiedTailPadding | None = None,
) -> TailBatchTrace:
    import torch

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    batches, train_step = make_trial()
    torch.cuda.synchronize(device)
    setup_peak = torch.cuda.max_memory_reserved(device)
    choice = padding.decisions[0] if padding is not None else None
    steps = []
    for index, (inputs, targets) in enumerate(batches, 1):
        if (inputs.device.type != "cpu" or targets.device.type != "cpu" or inputs.ndim < 2
                or inputs.shape[0] == 0 or targets.shape != (inputs.shape[0],) or targets.dtype != torch.long):
            raise ValueError("Yield nonempty CPU input batches and one CPU torch.long class index per row.")
        real_rows, sample_shape = inputs.shape[0], tuple(inputs.shape[1:])
        before = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
        if choice is not None and choice.sample_shape == sample_shape and choice.real_rows == real_rows:
            inputs, targets = padding.pad_batch(inputs, targets)
        oom = False
        try:
            train_step(inputs, targets)
            torch.cuda.synchronize(device)
        except torch.cuda.OutOfMemoryError:
            oom = True
        steps.append(TailMemoryStep(index, tuple(inputs.shape), real_rows, before,
                                    torch.cuda.max_memory_reserved(device),
                                    torch.cuda.max_memory_allocated(device), oom))
        if oom:
            break
    if not steps:
        raise ValueError("The trial factory must yield at least one batch.")
    return TailBatchTrace(setup_peak, tuple(steps))


def diagnose_tail_padding(
    plan: VariableBatchPlan,
    make_trial: _TrialFactory,
    workload: Callable[[ReplayConfig, int], None],
    *,
    budget_bytes: int,
    device: str = "cuda:0",
    repeats: int = 2,
) -> TailPaddingDiagnosis:
    """Locate the first failure and replay the schedule with verified masked padding.

    make_trial returns CPU classification batches and a fresh training callback.
    Every call must replay the same data and order from equivalent starting
    state. The training callback transfers data and uses ignore_index=-100.
    Workload is the isolated probe accepted by verify_tail_padding. It must
    handle padded shapes, fill dummy targets with -100, and use the same
    precision and training operations.

    The trace observes absolute peak PyTorch reserved bytes and synchronizes
    each step. It does not enforce a hard allocator limit. The isolated
    verifier still compares added memory against its measured full batch.
    """
    if type(budget_bytes) is not int or budget_bytes < 1:
        raise ValueError("budget_bytes must be a positive integer.")
    if type(repeats) is not int or repeats < 2:
        raise ValueError("Use at least two repeats to verify a tail size.")

    import torch

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Tail padding diagnosis requires an available CUDA device.")
    with torch.cuda.device(target), torch.enable_grad():
        baseline = _trace_batches(make_trial, target)
        if baseline.setup_peak_reserved_bytes > budget_bytes:
            return TailPaddingDiagnosis(budget_bytes, baseline, issue="Setup already exceeded the VRAM budget.")
        spike = baseline.first_over_budget(budget_bytes)
        if spike is None:
            return TailPaddingDiagnosis(budget_bytes, baseline)
        shape = spike.shape[1:]
        try:
            full = plan.batch_for(shape)
        except KeyError:
            full = None
        if full is None or not 0 < spike.real_rows < full:
            return TailPaddingDiagnosis(budget_bytes, baseline,
                                        issue="The first failing batch is not a planned short tail.")
        try:
            padding = verify_tail_padding(plan, workload, [(shape, spike.real_rows)], device=str(target),
                                          budget_bytes=budget_bytes, repeats=repeats, require_padding=True)
        except _TailVerificationFailed as exc:
            return TailPaddingDiagnosis(budget_bytes, baseline, issue=str(exc))
        replay = _trace_batches(make_trial, target, padding)

    def signature(step: TailMemoryStep) -> tuple[int, tuple[int, ...]]:
        return step.real_rows, step.shape[1:]

    if any(signature(a) != signature(b) for a, b in zip(baseline.steps, replay.steps)):
        raise ValueError("The trial factory must replay the same batch shapes and real row counts in order.")
    if len(replay.steps) != len(baseline.steps) and not (baseline.steps[-1].oom or replay.steps[-1].oom):
        raise ValueError("The trial factory must replay the same number of batches.")
    issue = None
    if replay.setup_peak_reserved_bytes > budget_bytes:
        issue = "The padded replay setup exceeded the VRAM budget."
    else:
        failure = replay.first_over_budget(budget_bytes)
        if failure is not None:
            issue = f"The padded replay still failed the VRAM check at batch {failure.batch_index}."
    return TailPaddingDiagnosis(budget_bytes, baseline, replay, padding, issue)

