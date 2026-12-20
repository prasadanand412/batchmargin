from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING

from .chunked_ce import ChunkedCEAudit, ChunkedCETrial, _capture_update, _compare_updates, _time_updates
from .resident import _target

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module
    from torch.optim import Optimizer

    _Loss = Callable[[Module, Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class CausalTokenBatch:
    """Right-padded CPU inputs, aligned next-token targets, and real row lengths."""

    input_ids: Tensor
    targets: Tensor
    lengths: Tensor


@dataclass(frozen=True)
class LengthMicrobatchConfig:
    group_by_length: bool = False
    pad_to_multiple: int = 1

    def __post_init__(self) -> None:
        if type(self.group_by_length) is not bool:
            raise ValueError("group_by_length must be a boolean.")
        if type(self.pad_to_multiple) is not int or self.pad_to_multiple < 1:
            raise ValueError("pad_to_multiple must be a positive integer.")

    @property
    def name(self) -> str:
        order = "grouped" if self.group_by_length else "dynamic"
        return f"{order}, round to {self.pad_to_multiple}" if self.pad_to_multiple > 1 else f"{order}, exact"


_DYNAMIC = LengthMicrobatchConfig()
_CANDIDATES = (_DYNAMIC, *(LengthMicrobatchConfig(True, multiple) for multiple in (1, 16, 32)))


def _prepare(batch, config, microbatch_size, pad_token_id, ignore_index):
    import torch
    from torch.nn.functional import pad

    inputs, targets, lengths = batch.input_ids, batch.targets, batch.lengths
    if any(t.device.type != "cpu" or t.dtype != torch.long for t in (inputs, targets, lengths)):
        raise ValueError("input_ids, targets and lengths must be CPU torch.long tensors.")
    if (inputs.ndim != 2 or not inputs.numel() or inputs.shape != targets.shape
            or lengths.shape != (inputs.shape[0],)):
        raise ValueError("Expected aligned nonempty [rows, tokens] inputs and targets, and one length per row.")
    if bool(((lengths < 1) | (lengths > inputs.shape[1])).any()):
        raise ValueError("Lengths must be within the input width.")
    right_pad = torch.arange(inputs.shape[1]) >= lengths[:, None]
    supervised = targets.ne(ignore_index)
    if bool((supervised & right_pad).any()):
        raise ValueError("Targets past each sequence length must be ignored.")
    total = int(supervised.sum())
    if not total:
        raise ValueError("The effective batch must have at least one supervised target.")

    order = lengths.argsort(stable=True) if config.group_by_length else torch.arange(len(lengths))
    multiple = config.pad_to_multiple
    parts, slots = [], 0
    for indices in order.split(microbatch_size):
        width = ((int(lengths[indices].max()) + multiple - 1) // multiple) * multiple
        slots += len(indices) * width
        count = int(supervised[indices].sum())
        if not count:
            continue
        rows = inputs[indices, :width].masked_fill(right_pad[indices, :width], pad_token_id)
        labels = targets[indices, :width]
        extra = width - rows.shape[1]
        if extra:
            rows = pad(rows, (0, extra), value=pad_token_id)
            labels = pad(labels, (0, extra), value=ignore_index)
        parts.append((rows, labels, count / total))
    return parts, int(lengths.sum()), slots


def _update(model, optimizer, parts, loss, device):
    optimizer.zero_grad(set_to_none=True)
    total = None
    for inputs, targets, fraction in parts:
        scaled = loss(model, inputs.to(device), targets.to(device)) * fraction
        scaled.backward()
        value = scaled.detach()
        total = value if total is None else total + value
    optimizer.step()
    return total


def length_microbatch_step(
    model: Module,
    optimizer: Optimizer,
    batch: CausalTokenBatch,
    loss: _Loss,
    *,
    config: LengthMicrobatchConfig,
    microbatch_size: int,
    device: str = "cuda:0",
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> Tensor:
    """Apply a configuration to one effective batch and return its detached loss."""
    if type(microbatch_size) is not int or microbatch_size < 1:
        raise ValueError("microbatch_size must be a positive integer.")
    parts, _, _ = _prepare(batch, config, microbatch_size, pad_token_id, ignore_index)
    return _update(model, optimizer, parts, loss, device)


@dataclass(frozen=True)
class LengthMicrobatchResult:
    config: LengthMicrobatchConfig
    trials: tuple[ChunkedCETrial, ...]
    audits: tuple[ChunkedCEAudit | None, ...]
    padding_fraction: float

    @property
    def fits(self) -> bool:
        return all(trial.status == "ok" for trial in self.trials)

    @property
    def audits_passed(self) -> bool:
        return bool(self.audits) and all(audit is not None and audit.passed for audit in self.audits)

    @property
    def median_real_tokens_per_second(self) -> float | None:
        rates = [trial.tokens_per_second for trial in self.trials if trial.tokens_per_second is not None]
        return median(rates) if rates else None


@dataclass(frozen=True)
class LengthMicrobatchReport:
    results: tuple[LengthMicrobatchResult, ...]
    recommended: LengthMicrobatchConfig | None
    budget_bytes: int

    def summary(self) -> str:
        lines = ["Padding | real tokens/s | padding waste | peak allocated / reserved MiB | audits"]
        for row in self.results:
            rate = row.median_real_tokens_per_second
            speed = f"{rate:,.0f}" if rate is not None else "unavailable"
            a = max(t.peak_allocated_bytes for t in row.trials) / 2**20
            r = max(t.peak_reserved_bytes for t in row.trials) / 2**20
            passed = sum(audit is not None and audit.passed for audit in row.audits)
            status = "" if row.fits else f" [{', '.join(sorted({t.status for t in row.trials if t.status != 'ok'}))}]"
            lines.append(f"{row.config.name} | {speed} | {row.padding_fraction:.1%} | "
                         f"{a:.1f} / {r:.1f} | {passed}/{len(row.audits)}{status}")
        recommendation = self.recommended.name if self.recommended else "none"
        lines.append(f"Recommended: {recommendation}")
        return "\n".join(lines)


def tune_length_microbatching(
    make_state: Callable[[], tuple[Module, Optimizer]],
    batches: Sequence[CausalTokenBatch],
    loss: _Loss,
    *,
    microbatch_size: int,
    budget_bytes: int,
    candidates: Sequence[LengthMicrobatchConfig] = _CANDIDATES,
    audit_batches: Sequence[CausalTokenBatch] | None = None,
    audit_budget_bytes: int | None = None,
    warmup_steps: int = 2,
    repeats: int = 3,
    loss_atol: float = 1e-3,
    max_gradient_error: float = .01,
    max_update_error: float = .01,
    pad_token_id: int = 0,
    ignore_index: int = -100,
    seed: int = 42,
    device: str = "cuda:0",
) -> LengthMicrobatchReport:
    """Compare dynamic padding and length grouping within each optimizer update.

    Supply a causal right-padded workload and a mean loss over supervised
    targets. Each trial uses the same batch order and fresh training state.
    CPU planning is done before timing; transfers and training are timed.
    The audit uses ordinary dynamic padding as the reference. The first timed
    batch is audited by default; supply audit_batches to check more shapes.
    """
    import torch

    if any(type(n) is not int or n < 1 for n in (microbatch_size, budget_bytes, repeats)):
        raise ValueError("microbatch_size, budget_bytes and repeats must be positive integers.")
    if type(warmup_steps) is not int or not 0 <= warmup_steps < len(batches):
        raise ValueError("Supply at least one batch after warmup.")
    if audit_budget_bytes is not None and (type(audit_budget_bytes) is not int or audit_budget_bytes < 1):
        raise ValueError("audit_budget_bytes must be a positive integer.")
    limits = (loss_atol, max_gradient_error, max_update_error)
    if any(not isfinite(n) or n < 0 for n in limits):
        raise ValueError("Audit tolerances must be finite and nonnegative.")
    configs = tuple(candidates)
    if not configs or len(set(configs)) != len(configs):
        raise ValueError("candidates must contain distinct configurations.")
    if _DYNAMIC not in configs:
        configs = (_DYNAMIC, *configs)
    audit_inputs = (batches[warmup_steps],) if audit_batches is None else tuple(audit_batches)
    if not audit_inputs:
        raise ValueError("Provide at least one audit batch.")

    target = _target(device)
    trials = {config: [] for config in configs}
    audits = {config: [] for config in configs}
    padding = {}

    def steps(entries, run_seed):
        torch.random.default_generator.manual_seed(run_seed)
        torch.cuda.manual_seed(run_seed)
        model, optimizer = make_state()
        iterator = iter(entries)
        return model, lambda: _update(model, optimizer, next(iterator), loss, target)

    def plan(batch, config):
        return _prepare(batch, config, microbatch_size, pad_token_id, ignore_index)

    measured = len(batches) - warmup_steps

    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        for repeat in range(repeats):
            offset = repeat % len(configs)
            for config in configs[offset:] + configs[:offset]:
                plan_rows = [plan(batch, config) for batch in batches]
                entries = [entry[0] for entry in plan_rows]
                real = sum(entry[1] for entry in plan_rows[warmup_steps:])
                slots = sum(entry[2] for entry in plan_rows[warmup_steps:])
                padding[config] = (slots - real) / slots
                trials[config].append(_time_updates(
                    lambda: steps(entries, seed + repeat), target, budget_bytes,
                    warmup_steps, measured, real / measured,
                ))

        cap = budget_bytes if audit_budget_bytes is None else audit_budget_bytes
        for batch in audit_inputs:
            reference = _capture_update(lambda: steps([plan(batch, _DYNAMIC)[0]], seed), target, cap)
            reference_check = _compare_updates(reference, reference, limits) if reference is not None else None
            audits[_DYNAMIC].append(reference_check)
            for config in configs:
                if config == _DYNAMIC:
                    continue
                check = None
                if reference_check is not None and reference_check.passed and all(
                    row.status == "ok" for row in trials[config]
                ):
                    candidate = _capture_update(lambda: steps([plan(batch, config)[0]], seed), target, cap)
                    if candidate is not None:
                        check = _compare_updates(reference, candidate, limits)
                    del candidate
                audits[config].append(check)
            del reference

    results = tuple(LengthMicrobatchResult(config, tuple(trials[config]), tuple(audits[config]), padding[config])
                    for config in configs)
    eligible = (r for r in results if r.fits and r.audits_passed)
    best = max(eligible, key=lambda r: r.median_real_tokens_per_second, default=None)
    return LengthMicrobatchReport(results, best.config if best else None, budget_bytes)
