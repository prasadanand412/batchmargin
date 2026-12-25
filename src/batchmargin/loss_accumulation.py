from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING

from .chunked_ce import (
    ChunkedCEResult,
    _capture_update,
    _compare_updates,
    _precomputed_chunked_cross_entropy,
    _time_updates,
    chunked_linear_cross_entropy,
)
from .resident import _target

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module
    from torch.optim import Optimizer


@dataclass(frozen=True)
class LossAccumulationConfig:
    """Leading rows per microbatch and token slots per loss chunk (None for full logits)."""

    microbatch_size: int
    chunk_size: int | None = None
    skip_ignored: bool = field(default=False, kw_only=True)
    precompute_gradients: bool = field(default=False, kw_only=True)
    skip_final_block_rows: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.microbatch_size) is not int or self.microbatch_size < 1:
            raise ValueError("microbatch_size must be a positive integer.")
        if self.chunk_size is not None and (type(self.chunk_size) is not int or self.chunk_size < 1):
            raise ValueError("chunk_size must be a positive integer or None.")
        if type(self.skip_ignored) is not bool or (self.skip_ignored and self.chunk_size is None):
            raise ValueError("skip_ignored must be a boolean and requires a chunk size when enabled.")
        if type(self.precompute_gradients) is not bool or (self.precompute_gradients and self.chunk_size is None):
            raise ValueError("precompute_gradients must be a boolean and requires a chunk size when enabled.")
        if type(self.skip_final_block_rows) is not bool or (self.skip_final_block_rows and not self.skip_ignored):
            raise ValueError("skip_final_block_rows must be a boolean and requires skip_ignored=True.")


@dataclass(frozen=True)
class LossAccumulationRun:
    """Training state and a mean valid-token loss for a slice of the batch.

    For skip-ignored and precomputed-gradient candidates, supply linear_head
    returning features and the bias-free head weight before vocabulary projection.
    For final-block skipping, final_block_head receives the same slice and
    its flattened valid token indices. Return only those rows in index order.
    """

    model: Module
    optimizer: Optimizer
    targets: Tensor
    loss: Callable[[slice, int | None], Tensor]
    ignore_index: int = -100
    linear_head: Callable[[slice], tuple[Tensor, Tensor]] | None = field(default=None, kw_only=True)
    final_block_head: Callable[[slice, Tensor], tuple[Tensor, Tensor]] | None = field(default=None, kw_only=True)


def _prepare_step(run: LossAccumulationRun, config: LossAccumulationConfig) -> Callable[[], Tensor]:
    import torch

    targets = run.targets
    if targets.dtype != torch.long or not targets.ndim or not targets.numel():
        raise ValueError("targets must be a nonempty torch.long tensor with a leading batch dimension.")
    rows = targets.shape[0]
    if config.microbatch_size > rows:
        raise ValueError("microbatch_size must not exceed the effective batch's row count.")
    counts = targets.reshape(rows, -1).ne(run.ignore_index).sum(dim=1).tolist()
    valid = sum(counts)
    if not valid:
        raise ValueError("The effective batch must have at least one valid target.")

    parts = []
    for start in range(0, rows, config.microbatch_size):
        stop = min(start + config.microbatch_size, rows)
        count = sum(counts[start:stop])
        if count:
            parts.append((slice(start, stop), count / valid, count))

    if config.skip_ignored or config.precompute_gradients:
        linear_head = run.linear_head
        if linear_head is None:
            raise ValueError("skip_ignored and precompute_gradients candidates require LossAccumulationRun.linear_head.")

        final_block_head = run.final_block_head
        if config.skip_final_block_rows and final_block_head is None:
            raise ValueError("skip_final_block_rows requires LossAccumulationRun.final_block_head.")

        def weighted_loss(rows_slice, portion, count):
            labels = targets[rows_slice]
            skip = config.skip_ignored and not config.skip_final_block_rows
            if config.skip_final_block_rows and count < labels.numel():
                labels = labels.reshape(-1)
                keep = labels.ne(run.ignore_index).nonzero(as_tuple=True)[0]
                features, weight = final_block_head(rows_slice, keep)
                labels = labels.index_select(0, keep)
            else:
                features, weight = linear_head(rows_slice)
            if config.precompute_gradients:
                return _precomputed_chunked_cross_entropy(
                    features, weight, labels, chunk_size=config.chunk_size,
                    ignore_index=run.ignore_index, skip_ignored=skip, loss_weight=portion,
                )
            return chunked_linear_cross_entropy(
                features, weight, labels, chunk_size=config.chunk_size,
                ignore_index=run.ignore_index, skip_ignored=skip,
            ) * portion
    else:
        def weighted_loss(rows_slice, portion, count):
            return run.loss(rows_slice, config.chunk_size) * portion

    def step() -> Tensor:
        run.optimizer.zero_grad(set_to_none=True)
        total = None
        for rows_slice, portion, count in parts:
            scaled = weighted_loss(rows_slice, portion, count)
            scaled.backward()
            detached = scaled.detach()
            total = detached if total is None else total + detached
        run.optimizer.step()
        return total

    return step


def accumulated_cross_entropy_step(run: LossAccumulationRun, config: LossAccumulationConfig) -> Tensor:
    """Perform one optimizer update; return detached mean loss over valid targets."""
    return _prepare_step(run, config)()


@dataclass(frozen=True)
class LossAccumulationResult(ChunkedCEResult):
    microbatch_size: int = field(kw_only=True)
    skip_ignored: bool = field(default=False, kw_only=True)
    precompute_gradients: bool = field(default=False, kw_only=True)
    skip_final_block_rows: bool = field(default=False, kw_only=True)

    @property
    def config(self) -> LossAccumulationConfig:
        return LossAccumulationConfig(
            self.microbatch_size, self.chunk_size,
            skip_ignored=self.skip_ignored, precompute_gradients=self.precompute_gradients,
            skip_final_block_rows=self.skip_final_block_rows,
        )


@dataclass(frozen=True)
class LossAccumulationReport:
    budget_bytes: int
    tokens_per_update: int
    results: tuple[LossAccumulationResult, ...]
    recommended: LossAccumulationConfig | None
    issue: str | None = None

    def summary(self) -> str:
        lines = ["Microbatch rows / loss chunk | tokens/s | peak allocated / reserved MiB | audit"]
        for result in self.results:
            config = result.config
            rate = result.median_tokens_per_second
            speed = f"{rate:,.0f}" if rate is not None else "unavailable"
            allocated = max(trial.peak_allocated_bytes for trial in result.trials) / 2**20
            reserved = max(trial.peak_reserved_bytes for trial in result.trials) / 2**20
            audit = "unavailable"
            if result.audit:
                check = result.audit
                verdict = "passed" if check.passed else "failed"
                audit = f"{verdict} (loss delta {check.loss_error:.3g}, gradient {check.relative_gradient_error:.3%}, update {check.relative_update_error:.3%})"
            failed = sorted({trial.status for trial in result.trials if trial.status != "ok"})
            if failed:
                audit += f" [{', '.join(failed)}]"
            chunk = str(config.chunk_size or "full")
            if config.skip_final_block_rows:
                chunk += " (skip final-block rows)"
            elif config.skip_ignored:
                chunk += " (skip ignored)"
            if config.precompute_gradients:
                chunk += " (precomputed gradients)"
            lines.append(f"{config.microbatch_size} / {chunk} | {speed} | {allocated:.1f} / {reserved:.1f} | {audit}")
        lines.append(f"Recommended: {self.recommended}" if self.recommended else
                     self.issue or "No configuration fit the cap and passed the audit.")
        return "\n".join(lines)


def tune_loss_accumulation(
    make_run: Callable[[], LossAccumulationRun],
    candidates: Iterable[LossAccumulationConfig],
    *,
    reference: LossAccumulationConfig,
    tokens: int,
    budget_bytes: int,
    audit_budget_bytes: int | None = None,
    warmup_steps: int = 2,
    measured_steps: int = 6,
    repeats: int = 3,
    loss_atol: float = 1e-3,
    max_gradient_error: float = 0.01,
    max_update_error: float = 0.01,
    device: str = "cuda:0",
    seed: int = 42,
) -> LossAccumulationReport:
    """Compare loss chunks and row splits at a fixed effective batch size.

    The factory must supply fresh matched model and optimizer state, input
    data, and targets. The reference uses full-logit loss and is timed along
    with candidates. The optional audit cap can accommodate a reference that
    exceeds the timing cap. Only all-trial fits with a passing same-batch
    loss, gradient, and optimizer-update audit can be recommended.
    Skip-ignored and precomputed-gradient candidates use the run's linear_head
    callback with matching targets. Supply a fixed batch with a representative
    ignored-target ratio.
    Final-block skipping requires final_block_head to preserve full attention
    context and return the requested rows before vocabulary projection.
    """
    import torch

    configs = tuple(candidates)
    if not configs or len(set(configs)) != len(configs):
        raise ValueError("candidates must contain distinct configurations.")
    if reference.chunk_size is not None:
        raise ValueError("The reference must use full-logit loss (chunk_size=None).")
    if reference not in configs:
        configs = (reference, *configs)
    if any(type(n) is not int or n < 1 for n in (tokens, budget_bytes, measured_steps, repeats)):
        raise ValueError("tokens, budget_bytes, measured_steps and repeats must be positive integers.")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer.")
    if audit_budget_bytes is not None and (type(audit_budget_bytes) is not int or audit_budget_bytes < 1):
        raise ValueError("audit_budget_bytes must be a positive integer.")
    limits = (loss_atol, max_gradient_error, max_update_error)
    if any(not isfinite(limit) or limit < 0 for limit in limits):
        raise ValueError("Audit tolerances must be finite and nonnegative.")

    target = _target(device)
    audit_cap = budget_bytes if audit_budget_bytes is None else audit_budget_bytes
    expected = None

    def prepare(config, repeat):
        nonlocal expected
        torch.random.default_generator.manual_seed(seed + repeat)
        torch.cuda.manual_seed(seed + repeat)
        run = make_run()
        if run.targets.numel() != tokens:
            raise ValueError("tokens must equal the number of target slots per effective update.")
        observed = (run.targets.detach().to("cpu", copy=True), run.ignore_index)
        if expected is None:
            expected = observed
        elif observed[1] != expected[1] or not torch.equal(observed[0], expected[0]):
            raise ValueError("make_run must return identical targets and ignore_index for every trial.")
        return run.model, _prepare_step(run, config)

    trials = {config: [] for config in configs}
    audits = {}
    issue = None
    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        for repeat in range(repeats):
            offset = repeat % len(configs)
            for config in configs[offset:] + configs[:offset]:
                trials[config].append(_time_updates(
                    lambda: prepare(config, repeat), target, budget_bytes, warmup_steps, measured_steps, tokens,
                ))

        original = _capture_update(lambda: prepare(reference, 0), target, audit_cap)
        if original is not None:
            audits[reference] = _compare_updates(original, original, limits)
        if reference not in audits or not audits[reference].passed:
            issue = "The full-logit reference audit failed. No verified recommendation."
        else:
            for config in configs:
                if config == reference or any(trial.status != "ok" for trial in trials[config]):
                    continue
                candidate = _capture_update(lambda: prepare(config, 0), target, audit_cap)
                if candidate is not None:
                    audits[config] = _compare_updates(original, candidate, limits)
                    del candidate

    results = tuple(
        LossAccumulationResult(config.chunk_size, tuple(trials[config]), audits.get(config),
                               microbatch_size=config.microbatch_size, skip_ignored=config.skip_ignored,
                               precompute_gradients=config.precompute_gradients,
                               skip_final_block_rows=config.skip_final_block_rows)
        for config in configs
    )
    eligible = (row for row in results if row.fits and row.audit is not None and row.audit.passed)
    fastest = max(eligible, key=lambda row: row.median_tokens_per_second, default=None)
    return LossAccumulationReport(budget_bytes, tokens, results, fastest.config if fastest else None, issue)
