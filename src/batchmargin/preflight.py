from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import isfinite
from typing import TYPE_CHECKING, Callable, Iterable, TypeVar

from .cuda import Recommendation, find_batch_size
from .dataloader import LoaderConfig, LoaderReport, benchmark_dataloader
from .memory_growth import MemoryGrowthReport, check_memory_growth
from .one_batch import OneBatchReport, OneBatchRun, check_one_batch
from .throughput import BatchThroughput, ThroughputReport, ThroughputTrial, benchmark_throughput


if TYPE_CHECKING:
    from torch import Tensor, nn
    from torch.optim import Optimizer

Batch = TypeVar("Batch")
DEFAULT_MIN_LOSS_DROP = 0.01
_NO_LOADER = "No loader configuration completed within the VRAM budget."


@dataclass(frozen=True)
class PreflightWorkload:
    make_one_batch_run: Callable[[], OneBatchRun]
    make_step: Callable[[int], Callable[[], None]]
    make_loader: Callable[[int, LoaderConfig], Iterable]
    make_loader_step: Callable[[int], Callable[[object], None]]
    make_sized_one_batch_run: Callable[[int], OneBatchRun] | None = None
    check_batch_size: int | None = None

    @classmethod
    def from_training(
        cls,
        *,
        make_state: Callable[[], tuple[nn.Module, Optimizer]],
        make_batch: Callable[[int], Batch],
        loss: Callable[[nn.Module, Batch], Tensor],
        make_loader: Callable[[int, LoaderConfig], Iterable[Batch]],
        check_batch_size: int = 16,
        train_step: Callable[[nn.Module, Optimizer, Batch], None] | None = None,
    ) -> PreflightWorkload:
        """Build the callbacks from shared, disposable training state.

        An optional custom step drives the benchmarks. The one-batch check
        still uses the supplied loss and a standard optimizer update.
        """
        if type(check_batch_size) is not int or check_batch_size < 1:
            raise ValueError("check_batch_size must be a positive integer")

        def standard_step(model, optimizer, batch):
            optimizer.zero_grad(set_to_none=True)
            loss(model, batch).backward()
            optimizer.step()

        update = standard_step if train_step is None else train_step

        def make_one_batch_run(size=check_batch_size):
            model, optimizer = make_state()
            batch = make_batch(size)
            return OneBatchRun(model, optimizer, lambda: loss(model, batch))

        def make_loader_step(_):
            model, optimizer = make_state()
            model.train()
            return lambda batch: update(model, optimizer, batch)

        def make_step(size):
            step = make_loader_step(size)
            batch = make_batch(size)
            return lambda: step(batch)

        return cls(make_one_batch_run, make_step, make_loader, make_loader_step, make_one_batch_run, check_batch_size)


@dataclass(frozen=True)
class PreflightWarning:
    code: str
    message: str


@dataclass(frozen=True)
class PreflightReport:
    one_batch: OneBatchReport
    memory: Recommendation | None = None
    throughput: ThroughputReport | None = None
    loader: LoaderReport | None = None
    recommended_batch: int | None = None
    stop_reason: str | None = None
    verification: MemoryGrowthReport | None = None
    diagnostic_batch_sizes: tuple[int, ...] = ()

    @property
    def failure_reason(self) -> str | None:
        if self.stop_reason is not None:
            return self.stop_reason
        if self.loader is None or self.loader.best_config is None:
            return _NO_LOADER
        return None

    @property
    def passed(self) -> bool:
        return self.failure_reason is None

    def warnings(self, min_relative_loss_drop: float = DEFAULT_MIN_LOSS_DROP) -> tuple[PreflightWarning, ...]:
        if not isfinite(min_relative_loss_drop) or not 0 <= min_relative_loss_drop <= 1:
            raise ValueError("Minimum relative loss drop must be a finite fraction between 0 and 1.")
        warnings = []
        change = self.one_batch.observed_loss_change
        relative = self.one_batch.relative_loss_drop
        if change is not None and change >= 0:
            warnings.append(PreflightWarning("loss_not_decreasing", "One-batch loss did not decrease."))
        elif relative is not None and relative < min_relative_loss_drop:
            warnings.append(PreflightWarning(
                "loss_drop_below_threshold",
                f"One-batch loss fell {relative:.2%}, below the {min_relative_loss_drop:.2%} target.",
            ))
        unused = self.one_batch.trainable_without_gradients
        if unused:
            warnings.append(PreflightWarning(
                "unused_trainable_parameters",
                f"No gradient observed for trainable parameters: {', '.join(unused)}",
            ))
        if self.verification is not None and self.verification.status == "sustained_growth":
            warnings.append(PreflightWarning(
                "sustained_memory_growth", "Longer verification observed sustained allocated memory growth.",
            ))
        return tuple(warnings)

    def summary(self, *, min_relative_loss_drop: float = DEFAULT_MIN_LOSS_DROP) -> str:
        lines = [f"One-batch check: {self.one_batch.steps_completed} steps"]
        if self.diagnostic_batch_sizes:
            tried = ", ".join(map(str, self.diagnostic_batch_sizes))
            lines.append(f"Diagnostic batch sizes tried: {tried}.")
        if self.one_batch.losses:
            lines.append(f"Loss: {self.one_batch.losses[0]:.4g} to {self.one_batch.losses[-1]:.4g}")
        change = self.one_batch.observed_loss_change
        if change is not None:
            relative = self.one_batch.relative_loss_drop
            detail = f" ({relative:.2%} relative drop)" if relative is not None else ""
            lines.append(f"Observed loss change: {change:+.4g}{detail}")
        lines.extend(f"Warning: {item.message}" for item in self.warnings(min_relative_loss_drop))
        if self.one_batch.stop_reason != "completed":
            lines.append(f"One-batch status: {self.one_batch.stop_reason}")
        if self.one_batch.non_finite_parameters:
            lines.append(f"Non-finite gradients: {', '.join(self.one_batch.non_finite_parameters)}")
        if self.one_batch.missing_from_optimizer:
            names = ", ".join(self.one_batch.missing_from_optimizer)
            lines.append(f"Missing from optimizer: {names}")
        if self.memory:
            lines.append(f"Verified memory probe batch: {self.memory.verified_batch}")
        if self.throughput:
            lines.append(f"Fastest median batch: {self.throughput.best_batch}")
            for batch in self.throughput.batches:
                rate = batch.median_samples_per_second
                completed = sum(trial.status == "ok" for trial in batch.trials)
                over_budget = sum(trial.status == "over_budget" for trial in batch.trials)
                if rate is None:
                    lines.append(f"  Batch {batch.batch_size}: no completed trials")
                else:
                    peak_mib = _peak_reserved(batch) / 1024**2
                    lines.append(
                        f"  Batch {batch.batch_size}: {_describe_rate(rate, batch.trials)} | "
                        f"{peak_mib:.1f} MiB peak reserved | {completed}/{len(batch.trials)} fit | {over_budget} over budget"
                    )
            lines.append(f"Recommended batch: {self.recommended_batch}")
        if self.loader:
            for result in self.loader.configurations:
                rate = result.median_samples_per_second
                wait = result.median_batch_wait_seconds
                rates = _describe_rate(rate, (item.throughput for item in result.trials))
                if wait is not None:
                    rates += f" | {1000 * wait:.2f} ms host wait"
                fit = sum(item.throughput.status == "ok" for item in result.trials)
                over_budget = sum(item.throughput.status == "over_budget" for item in result.trials)
                lines.append(f"  {result.config}: {rates} | {fit}/{len(result.trials)} fit | {over_budget} over budget")
            lines.append(f"Fastest loader within budget: {self.loader.best_config}")
            diagnosis = self.loader.diagnosis
            if diagnosis.throughput_gain_fraction is not None:
                lines.append(
                    f"Loader change {diagnosis.baseline_config} to {diagnosis.compared_config} "
                    f"improved median throughput by {diagnosis.throughput_gain_fraction:.1%} "
                    "and reduced host wait across trials."
                )
            else:
                lines.append("Loader diagnosis: inconclusive.")
        if self.verification is not None:
            change = self.verification.allocated_growth_bytes
            verification = f"Longer verification: {self.verification.status.replace('_', ' ')}."
            if change is not None:
                verification += f" Observed allocated change {change / 1024**2:+.2f} MiB."
            lines.append(verification)
        if self.stop_reason:
            lines.append(f"Stopped: {self.stop_reason}")
        return "\n".join(lines)


def run_preflight(
    workload: PreflightWorkload,
    batch_sizes: Iterable[int],
    loader_configs: Iterable[LoaderConfig],
    *,
    cap: int,
    device: str = "cuda:0",
    headroom: float = 0.15,
    near_tie: float = 0.02,
    check_steps: int = 30,
    probe_steps: int = 3,
    warmup_steps: int = 3,
    measured_steps: int = 10,
    repeats: int = 3,
    verify_steps: int = 0,
) -> PreflightReport:
    """Check training, find a batch that fits, compare speed, then tune loading.

    Workloads built with from_training start the diagnostic within cap and
    retry a smaller batch on CUDA OOM. Fixed diagnostic callbacks run once.
    """
    sizes = tuple(batch_sizes)
    configs = tuple(loader_configs)
    if cap < 1 or any(type(size) is not int or not 1 <= size <= cap for size in sizes):
        raise ValueError("Candidate sizes must be positive integers within cap")
    if not sizes or len(set(sizes)) != len(sizes) or not configs or len(set(configs)) != len(configs):
        raise ValueError("Supply unique candidate sizes and loader configurations")
    if not 0 <= near_tie < 1 or not 0 <= headroom < 1:
        raise ValueError("near_tie and headroom must be in [0, 1)")
    if min(check_steps, probe_steps, measured_steps, repeats) < 1 or warmup_steps < 0:
        raise ValueError("Use positive step counts and repeats, with nonnegative warmup_steps")

    if type(verify_steps) is not int or (verify_steps != 0 and verify_steps < 6):
        raise ValueError("verify_steps must be zero or at least six.")

    check, attempts = _run_diagnostic(workload, cap, check_steps)
    report = partial(PreflightReport, check, diagnostic_batch_sizes=attempts)
    if check.stop_reason == "oom":
        return report(stop_reason="The one-batch diagnostic ran out of CUDA memory.")
    if check.stop_reason != "completed" or check.missing_from_optimizer:
        return report(stop_reason="Fix the one-batch check before tuning.")

    def probe(size):
        step = workload.make_step(size)
        for _ in range(probe_steps):
            step()

    memory = find_batch_size(probe, device=device, cap=cap, headroom=headroom)
    if memory.verified_batch is None:
        return report(memory, stop_reason="No batch passed memory verification.")

    eligible = tuple(size for size in sizes if size <= memory.verified_batch)
    if not eligible:
        eligible = (memory.verified_batch,)
    verification_budget = next(
        reading.result.budget_bytes
        for reading in reversed(memory.readings)
        if reading.phase == "verification" and reading.batch == memory.verified_batch
        and reading.result.status == "ok"
    )
    timing = dict(
        device=device, warmup_steps=warmup_steps, measured_steps=measured_steps, repeats=repeats,
        budget_bytes=verification_budget, headroom_bytes=memory.headroom_bytes,
    )
    throughput = benchmark_throughput(workload.make_step, eligible, **timing)
    recommended = _recommend(throughput, near_tie)
    if recommended is None:
        return report(memory, throughput, stop_reason="No candidate completed all throughput trials within the VRAM budget.")

    loader = benchmark_dataloader(
        lambda config: workload.make_loader(recommended, config),
        lambda: workload.make_loader_step(recommended),
        configs, batch_size=recommended, **timing,
    )
    if loader.best_config is None:
        return report(memory, throughput, loader, stop_reason=_NO_LOADER)
    verification = None
    if verify_steps:
        verification = check_memory_growth(
            lambda: workload.make_step(recommended), device=device,
            warmup_steps=warmup_steps, measured_steps=verify_steps,
        )
        if verification.status == "oom":
            return report(
                memory, throughput, loader,
                stop_reason=f"Longer verification hit CUDA OOM at batch {recommended}.",
                verification=verification,
            )
    return report(memory, throughput, loader, recommended, verification=verification)


def _run_diagnostic(workload, cap, steps):
    import torch

    attempts = []
    factory = workload.make_sized_one_batch_run
    size = min(cap, workload.check_batch_size or cap) if factory is not None else None
    make_run = workload.make_one_batch_run
    while True:
        if size is not None:
            attempts.append(size)
            make_run = partial(factory, size)
        try:
            return check_one_batch(make_run, steps=steps), tuple(attempts)
        except torch.cuda.OutOfMemoryError:
            pass
        # The failed run is out of scope before clearing the allocator and retrying.
        torch.cuda.empty_cache()
        if size is None or size == 1:
            return OneBatchReport((), 0, (), "oom"), tuple(attempts)
        size = (size + 1) // 2


def _describe_rate(rate: float | None, trials: Iterable[ThroughputTrial]) -> str:
    if rate is None:
        return "no completed trials"
    measured = [trial.samples_per_second for trial in trials if trial.samples_per_second is not None]
    description = f"{rate:.1f} samples/s median"
    if len(measured) > 1:
        description += f" (range {min(measured):.1f}–{max(measured):.1f})"
    return description


def _peak_reserved(batch: BatchThroughput) -> int:
    return max(trial.peak_reserved_bytes for trial in batch.trials if trial.peak_reserved_bytes is not None)


def _recommend(report: ThroughputReport, tolerance: float) -> int | None:
    candidates = [
        (batch, batch.median_samples_per_second)
        for batch in report.batches
        if batch.trials and all(trial.status == "ok" for trial in batch.trials)
    ]
    if not candidates:
        return None
    threshold = max(rate for _, rate in candidates) * (1 - tolerance)
    tied = [batch for batch, rate in candidates if rate >= threshold]
    return min(tied, key=lambda batch: (_peak_reserved(batch), batch.batch_size)).batch_size
