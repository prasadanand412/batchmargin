from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING, Callable, Literal

from ._quality import QualityStatus, paired_quality_interval
from .memory_profile import _storage_counter
from .throughput import ThroughputTrial, _TrialUnavailable, _benchmark_trials

if TYPE_CHECKING:
    from torch.optim import Optimizer

AdamW8bitVariant = Literal["fused", "8bit", "hybrid-12"]
OptimizerFactory = Callable[..., "Optimizer"]
_HYBRID: AdamW8bitVariant = "hybrid-12"
_AP_MARGIN = 0.01


@dataclass(frozen=True)
class AdamW8bitResult:
    variant: AdamW8bitVariant
    trials: tuple[ThroughputTrial, ...]
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None
    optimizer_state_bytes: int | None
    fits_budget: bool
    uses_8bit_state: bool
    unavailable_reason: str | None = None

    def make_optimizer(self, params, **options) -> Optimizer:
        """Create a fresh optimizer using this result's measured policy."""
        import torch

        return _optimizer_builders(torch, hybrid=self.variant == _HYBRID)[self.variant](params, **options)

    @property
    def median_samples_per_second(self) -> float | None:
        rates = [trial.samples_per_second for trial in self.trials if trial.samples_per_second is not None]
        return median(rates) if rates else None


@dataclass(frozen=True)
class AdamW8bitQuality:
    margin: float
    seed_scores: tuple[tuple[int, float, float], ...]
    updates_per_seed: tuple[int, ...]
    confidence_interval: tuple[float, float]
    status: QualityStatus
    variant: AdamW8bitVariant = "8bit"


@dataclass(frozen=True)
class AdamW8bitReport:
    device: str
    budget_bytes: int
    results: tuple[AdamW8bitResult, ...]
    recommended: AdamW8bitResult | None
    quality: AdamW8bitQuality | None
    reason: str
    quality_checks: tuple[AdamW8bitQuality, ...] = ()

    def summary(self) -> str:
        def format_value(value, divisor=1):
            return "unavailable" if value is None else f"{value / divisor:.1f}"

        mib = 2**20
        lines = [
            f"AdamW comparison | reserved VRAM budget {self.budget_bytes / mib:.1f} MiB",
            "Optimizer | samples/s | peak allocated / reserved MiB | optimizer state MiB",
        ]
        for row in self.results:
            lines.append(
                f"{row.variant} | {format_value(row.median_samples_per_second)} | "
                f"{format_value(row.peak_allocated_bytes, mib)} / {format_value(row.peak_reserved_bytes, mib)} | "
                f"{format_value(row.optimizer_state_bytes, mib)}"
            )
            if row.unavailable_reason is not None:
                lines.append(f"  Unavailable: {row.unavailable_reason}")
        checks = self.quality_checks or ((self.quality,) if self.quality is not None else ())
        if not checks:
            lines.append("Held-out macro AP: not evaluated.")
        for check in checks:
            low, high = check.confidence_interval
            lines.append(
                f"Held-out macro AP ({check.variant}): {check.status} "
                f"(95% interval {100 * low:+.3f} to {100 * high:+.3f} percentage points)."
            )
        lines.append(f"Recommended: {self.recommended.variant if self.recommended else 'no switch'}. {self.reason}")
        return "\n".join(lines)


def _make_optimizer_capture(builder):
    instances = []

    def make_optimizer(*args, **kwargs):
        if instances:
            raise ValueError("Create one fresh optimizer per timing trial or held-out run.")
        optimizer = builder(*args, **kwargs)
        instances.append(optimizer)
        return optimizer

    return make_optimizer, instances


def _has_8bit_state(optimizer, variant, torch, target):
    minimum = 1
    if variant == _HYBRID:
        from ._hybrid_adamw import TENSOR_COUNT

        minimum = TENSOR_COUNT
    count = 0
    for state in optimizer.state.values():
        moment = state.get("state1")
        if isinstance(moment, torch.Tensor) and moment.dtype == torch.uint8 and moment.device == target:
            count += 1
    return count >= minimum


def _quality_gate(evaluate_ap, builders, candidate, seeds, reset_rng, torch, target):
    rows, updates = [], []
    variants = ("fused", candidate)
    for index, seed in enumerate(seeds):
        scores, counts = {}, {}
        order = variants if index % 2 == 0 else variants[::-1]
        for variant in order:
            reset_rng(seed)
            steps = 0

            def count_step(*args):
                nonlocal steps
                steps += 1

            def tracked_optimizer(*args, **kwargs):
                optimizer = builders[variant](*args, **kwargs)
                optimizer.register_step_post_hook(count_step)
                return optimizer

            make_optimizer, instances = _make_optimizer_capture(tracked_optimizer)
            score = float(evaluate_ap(make_optimizer, seed))
            if not isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Held-out macro AP must be finite and between 0 and 1.")
            if steps == 0 or not instances:
                raise ValueError("The held-out callback must train with the supplied optimizer factory.")
            if variant != "fused" and not _has_8bit_state(instances[0], variant, torch, target):
                raise ValueError("The held-out run must exercise 8-bit CUDA optimizer state.")
            scores[variant], counts[variant] = score, steps
            instances.clear()
        if counts["fused"] != counts[candidate]:
            raise ValueError("The held-out runs must complete the same optimizer update count per seed.")
        rows.append((seed, scores["fused"], scores[candidate]))
        updates.append(counts["fused"])
    interval, status = paired_quality_interval(rows, _AP_MARGIN)
    return AdamW8bitQuality(_AP_MARGIN, tuple(rows), tuple(updates), interval, status, candidate)


def _load_adamw8bit():
    try:
        from bitsandbytes.optim import AdamW8bit
    except ImportError as exc:
        raise RuntimeError("Install bitsandbytes with BatchMargin's 8bit extra to run this comparison.") from exc
    return AdamW8bit


def _optimizer_builders(torch, *, hybrid):
    AdamW8bit = _load_adamw8bit()

    def fused_adamw(params, **options):
        optimizer = torch.optim.AdamW(params, foreach=False, fused=True, **options)
        if any(not group["fused"] or group["foreach"] for group in optimizer.param_groups):
            raise ValueError("Fused AdamW groups must keep fused=True and foreach=False.")
        return optimizer

    def adamw8bit(params, **options):
        return AdamW8bit(params, is_paged=False, **options)

    builders = {"fused": fused_adamw, "8bit": adamw8bit}
    if hybrid:
        from ._hybrid_adamw import make_hybrid_adamw

        hybrid_builder = partial(make_hybrid_adamw, fused_builder=fused_adamw, quantized_builder=adamw8bit)
        builders = {"fused": fused_adamw, _HYBRID: hybrid_builder, "8bit": adamw8bit}
    return builders


def tune_adamw8bit(
    make_step: Callable[[OptimizerFactory], Callable[[], None]],
    *,
    batch_size: int,
    budget_bytes: int,
    evaluate_ap: Callable[[OptimizerFactory, int], float] | None = None,
    quality_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    device: str = "cuda:0",
    warmup_steps: int = 3,
    measured_steps: int = 10,
    repeats: int = 3,
    seed: int = 42,
    hybrid: bool = False,
) -> AdamW8bitReport:
    """Compare fused AdamW with non-paged bitsandbytes AdamW8bit on one CUDA GPU.

    make_step receives an AdamW factory. Build fresh model and optimizer state,
    then return a callback that processes batch_size examples per optimizer
    update. Include accumulation and autocast as needed. Use the same starting
    weights, data and common AdamW arguments for both optimizers.

    A switch requires every completed fused trial to exceed the peak reserved
    VRAM budget, every 8-bit trial to fit with actual 8-bit CUDA state, and a
    paired 95% macro AP interval within one percentage point. evaluate_ap
    receives the optimizer factory and seed, trains on matched data for equal
    optimizer updates, and returns the score on the same held-out split.
    Budget checks describe measured PyTorch allocator peaks, including setup
    and warmup. The comparison can run above the target to measure its peak.
    Set hybrid=True to try the twelve largest eligible tensors in 8-bit and
    keep the rest fused. Full 8-bit remains a fallback. For hybrid comparison,
    pass a flat parameter iterable and common AdamW settings in both callbacks.
    """
    if any(type(n) is not int or n < 1 for n in (batch_size, budget_bytes, warmup_steps, measured_steps, repeats)):
        raise ValueError("Batch size, budget, warmup steps, measured steps and repeats must be positive integers.")
    seeds = tuple(quality_seeds)
    if len(seeds) != 5 or any(type(s) is not int for s in seeds) or len(set(seeds)) != 5:
        raise ValueError("Supply five distinct integer quality seeds.")
    import torch

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("The 8-bit AdamW comparison requires an available CUDA device.")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    builders = _optimizer_builders(torch, hybrid=hybrid)
    variants = tuple(builders)
    peaks = {variant: [] for variant in variants}
    unavailable = {}

    def reset_rng(value):
        torch.random.default_generator.manual_seed(value)
        torch.cuda.manual_seed(value)

    def trial_factory(variant):
        reset_rng(seed)
        peaks[variant].append(None)
        factory, instances = _make_optimizer_capture(builders[variant])
        if hybrid:
            from ._hybrid_adamw import HybridUnavailable

            try:
                step = make_step(factory)
            except HybridUnavailable as exc:
                if variant != _HYBRID:
                    raise
                unavailable[variant] = str(exc)
                raise _TrialUnavailable(str(exc)) from exc
        else:
            step = make_step(factory)
        if not instances:
            raise ValueError("make_step must create an optimizer with the supplied factory.")
        optimizer = instances[0]
        calls = 0
        optimizer_bytes = 0
        quantized = False

        def run_step():
            nonlocal calls, optimizer_bytes, quantized
            step()
            calls += 1
            if calls == warmup_steps:
                optimizer_bytes = _storage_counter(torch, target)(optimizer.state)
                quantized = variant != "fused" and _has_8bit_state(optimizer, variant, torch, target)
            if calls == warmup_steps + measured_steps:
                peaks[variant][-1] = (
                    torch.cuda.max_memory_allocated(target), torch.cuda.max_memory_reserved(target),
                    optimizer_bytes, quantized,
                )

        return run_step

    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        _, trials = _benchmark_trials(
            trial_factory, variants, lambda _: batch_size, device=str(target),
            warmup_steps=warmup_steps, measured_steps=measured_steps, repeats=repeats,
            budget_bytes=None, headroom_bytes=0, counterbalance=True,
        )
        results = []
        completed_peaks = {}
        for variant in variants:
            rows = tuple(trials[variant])
            measured = [
                peak for peak, row in zip(peaks[variant], rows, strict=True)
                if peak is not None and row.status == "ok"
            ]
            completed_peaks[variant] = measured
            reserved = max((peak[1] for peak in measured), default=None)
            complete = len(measured) == repeats
            results.append(AdamW8bitResult(
                variant, rows, max((peak[0] for peak in measured), default=None), reserved,
                max((peak[2] for peak in measured), default=None),
                complete and reserved is not None and reserved <= budget_bytes,
                complete and all(peak[3] for peak in measured),
            ))

        recommendation = quality = None
        checks = []
        fused_peaks = completed_peaks["fused"]
        eligible = [row for row in results if row.fits_budget and row.uses_8bit_state]
        if len(fused_peaks) != repeats:
            reason = "Fused AdamW did not complete every trial, so its reserved VRAM was not verified."
        elif not all(peak[1] > budget_bytes for peak in fused_peaks):
            reason = "Fused AdamW did not exceed the budget in every trial."
        elif not eligible:
            reason = "No candidate completed every trial within budget with 8-bit CUDA state."
        elif evaluate_ap is None:
            reason = "The held-out macro AP check is required."
        else:
            for row in eligible:
                try:
                    quality = _quality_gate(evaluate_ap, builders, row.variant, seeds, reset_rng, torch, target)
                except torch.cuda.OutOfMemoryError:
                    reason = "The held-out macro AP check ran out of CUDA memory."
                    continue
                checks.append(quality)
                if quality.status == "within_margin":
                    recommendation = row
                    reason = "Fused exceeded the budget and the candidate fit and passed the held-out macro AP check."
                    break
                reason = "The held-out macro AP interval did not establish equivalence within one point."

    return AdamW8bitReport(str(target), budget_bytes, tuple(results), recommendation, quality, reason, tuple(checks))
