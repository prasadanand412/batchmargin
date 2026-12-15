from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .oom_replay import ReplayConfig
from .shape_plan import VariableBatchPlan
from .throughput import _benchmark_trials

if TYPE_CHECKING:
    from torch import Tensor


_IGNORE_INDEX = -100


class _TailVerificationFailed(RuntimeError):
    pass


@dataclass(frozen=True)
class TailPaddingDecision:
    sample_shape: tuple[int, ...]
    real_rows: int
    padded_rows: int
    peak_added_allocated_bytes: int
    peak_added_reserved_bytes: int


@dataclass(frozen=True)
class VerifiedTailPadding:
    """Measured row counts and masking helpers for classification batches."""

    plan: VariableBatchPlan
    decisions: tuple[TailPaddingDecision, ...]

    def batch_size_for(self, sample_shape: tuple[int, ...], real_rows: int) -> int:
        full = _full_batch_size(self.plan, sample_shape)
        if type(real_rows) is not int or not 1 <= real_rows <= full:
            raise ValueError(f"real_rows must be between 1 and the verified batch size ({full}).")
        if real_rows == full:
            return full
        for decision in self.decisions:
            if decision.sample_shape == sample_shape and decision.real_rows == real_rows:
                return decision.padded_rows
        raise ValueError(f"No verified tail size for {sample_shape} with {real_rows} real rows.")

    def pad_batch(self, inputs: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
        """Append zero inputs and ignored targets after spatial collation."""
        import torch

        if inputs.ndim < 2 or targets.shape != (inputs.shape[0],) or targets.dtype != torch.long:
            raise ValueError("Expected batched inputs and one torch.long class index per input.")
        shape = tuple(inputs.shape[1:])
        dummy_rows = self.batch_size_for(shape, inputs.shape[0]) - inputs.shape[0]
        if dummy_rows == 0:
            return inputs, targets
        return (
            torch.cat((inputs, inputs.new_zeros((dummy_rows, *shape)))),
            torch.cat((targets, targets.new_full((dummy_rows,), _IGNORE_INDEX))),
        )

    @staticmethod
    def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
        """Average cross-entropy over real rows and give dummy logits zero gradient."""
        from torch.nn.functional import cross_entropy

        return cross_entropy(logits, targets, ignore_index=_IGNORE_INDEX)


def _full_batch_size(plan: VariableBatchPlan, shape: tuple[int, ...]) -> int:
    try:
        full = plan.batch_for(shape)
    except KeyError:
        raise ValueError(f"No batch plan for {shape}.") from None
    if full is None:
        raise ValueError(f"No verified full batch size for {shape}.")
    return full


def _measure(workload, config, real_rows, *, device, repeats, budget_bytes):
    import torch

    peaks = []

    def factory(_):
        initial = torch.cuda.memory_allocated(device)

        def run():
            workload(config, real_rows)
            peaks.append(max(0, torch.cuda.max_memory_allocated(device) - initial))

        return run

    _, trials = _benchmark_trials(
        factory, (config.shape[0],), lambda size: size, device=device,
        warmup_steps=0, measured_steps=1, repeats=repeats,
        budget_bytes=budget_bytes, headroom_bytes=0,
    )
    rows = trials[config.shape[0]]
    if any(row.status != "ok" for row in rows):
        return None
    return max(peaks), max(row.peak_reserved_bytes for row in rows)


def verify_tail_padding(
    plan: VariableBatchPlan,
    workload: Callable[[ReplayConfig, int], None],
    tails: Iterable[tuple[tuple[int, ...], int]],
    *,
    device: str = "cuda:0",
    budget_bytes: int | None = None,
    repeats: int = 2,
    require_padding: bool = False,
) -> VerifiedTailPadding:
    """Find the smallest measured row count that fits each short batch.

    The workload gets the padded shape and the number of real rows. It should
    run representative training steps with fresh model and optimizer state and
    ignore the dummy targets. Full batches are remeasured to set allocated
    and reserved memory ceilings. A supplied budget further caps added
    reserved bytes. Checks measure isolated workloads on the configured GPU.
    Set require_padding if the original row count has already failed in context.
    """
    if type(repeats) is not int or repeats < 2:
        raise ValueError("Use at least two repeats to verify a tail size.")
    if budget_bytes is not None and (type(budget_bytes) is not int or budget_bytes < 1):
        raise ValueError("budget_bytes must be a positive integer.")
    requests = {}
    for shape, real_rows in tails:
        full = _full_batch_size(plan, shape)
        if type(real_rows) is not int or not 1 <= real_rows < full:
            raise ValueError(f"Tail for {shape} must contain fewer than {full} real rows and at least one.")
        requests.setdefault(shape, set()).add(real_rows)

    def measure(shape, padded_rows, real_rows, budget):
        return _measure(
            workload, ReplayConfig((padded_rows, *shape), plan.precision), real_rows,
            device=device, repeats=repeats, budget_bytes=budget,
        )

    decisions = []
    for shape, counts in requests.items():
        full = _full_batch_size(plan, shape)
        envelope = measure(shape, full, full, None)
        if envelope is None:
            raise _TailVerificationFailed(f"The full batch for {shape} failed during tail verification.")
        allocated_limit, reserved_limit = envelope
        if budget_bytes is not None:
            reserved_limit = min(reserved_limit, budget_bytes)
        for real_rows in sorted(counts):
            for padded_rows in range(real_rows + int(require_padding), full + 1):
                peaks = measure(shape, padded_rows, real_rows, reserved_limit)
                if peaks is not None and peaks[0] <= allocated_limit and peaks[1] <= reserved_limit:
                    decisions.append(TailPaddingDecision(shape, real_rows, padded_rows, *peaks))
                    break
            else:
                raise _TailVerificationFailed(f"No tail size for {shape} with {real_rows} real rows fit the measured budget.")
    return VerifiedTailPadding(plan, tuple(decisions))
