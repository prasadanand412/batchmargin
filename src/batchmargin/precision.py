from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
import random
from statistics import median
from typing import TYPE_CHECKING, Callable, Iterator, Literal

from ._quality import paired_quality_bounds, paired_quality_interval
from .one_batch import OneBatchRun
from .throughput import _benchmark_trials

if TYPE_CHECKING:
    from torch import dtype

PrecisionMode = Literal["fp32", "tf32", "bf16", "fp16"]
_QualityRule = Literal["noninferiority", "equivalence"]
_QualityStatus = Literal["within_margin", "noninferior", "better", "outside_margin", "inconclusive"]
_MODES: tuple[PrecisionMode, ...] = ("fp32", "tf32", "bf16", "fp16")


@contextmanager
def precision_settings(mode: PrecisionMode) -> Iterator[dtype | None]:
    """Apply FP32 compute flags and yield the dtype to autocast the forward pass."""
    if mode not in _MODES:
        raise ValueError(f"Unknown precision mode: {mode!r}")
    import torch

    enabled = mode == "tf32"
    modern = (
        torch.backends, torch.backends.cuda.matmul, torch.backends.cudnn,
        getattr(torch.backends.cudnn, "conv", None),
    )
    if all(hasattr(backend, "fp32_precision") for backend in modern):
        settings = [(backend, "fp32_precision", "tf32" if enabled else "ieee") for backend in modern]
    else:
        settings = [(torch.backends.cuda.matmul, "allow_tf32", enabled),
                    (torch.backends.cudnn, "allow_tf32", enabled)]
    previous = [(backend, name, getattr(backend, name)) for backend, name, _ in settings]
    try:
        for backend, name, value in settings:
            setattr(backend, name, value)
        yield {"bf16": torch.bfloat16, "fp16": torch.float16}.get(mode)
    finally:
        for backend, name, value in previous:
            setattr(backend, name, value)


@dataclass(frozen=True)
class PrecisionTrial:
    status: str
    samples_per_second: float | None
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None
    skipped_updates: int


@dataclass(frozen=True)
class PrecisionResult:
    mode: PrecisionMode
    trials: tuple[PrecisionTrial, ...]
    fits_budget: bool
    audit_status: str
    worst_relative_gradient_error: float | None
    min_gradient_cosine: float | None
    gradient_check_passed: bool = False

    @property
    def median_samples_per_second(self) -> float | None:
        rates = [row.samples_per_second for row in self.trials if row.samples_per_second is not None]
        return median(rates) if rates else None

    @property
    def peak_allocated_bytes(self) -> int | None:
        return max((row.peak_allocated_bytes for row in self.trials if row.peak_allocated_bytes is not None), default=None)

    @property
    def peak_reserved_bytes(self) -> int | None:
        return max((row.peak_reserved_bytes for row in self.trials if row.peak_reserved_bytes is not None), default=None)


@dataclass(frozen=True)
class PrecisionQuality:
    mode: PrecisionMode
    margin: float
    seed_scores: tuple[tuple[int, float, float], ...]
    confidence_interval: tuple[float, float]
    status: _QualityStatus
    rule: _QualityRule = "equivalence"
    lower_bound: float | None = None

    @property
    def passed(self) -> bool:
        return self.status in ("within_margin", "noninferior", "better")


@dataclass(frozen=True)
class PrecisionTuningReport:
    device: str
    budget_bytes: int
    results: tuple[PrecisionResult, ...]
    fastest: PrecisionResult | None
    recommended: PrecisionResult | None
    quality: PrecisionQuality | None
    performance_winner: PrecisionResult | None = None
    quality_checks: tuple[PrecisionQuality, ...] = ()

    def summary(self) -> str:
        def fmt(value, divisor=1):
            return "-" if value is None else f"{value / divisor:.1f}"

        lines = ["Precision | samples/s | allocated / reserved MiB | budget | skipped | audit"]
        for row in self.results:
            skips = sum(trial.skipped_updates for trial in row.trials)
            audit = row.audit_status
            if row.worst_relative_gradient_error is not None:
                audit += (f" (max relative L2 {row.worst_relative_gradient_error:.3g}, "
                          f"min cosine {row.min_gradient_cosine:.6f})")
            lines.append(
                f"{row.mode} | {fmt(row.median_samples_per_second)} | "
                f"{fmt(row.peak_allocated_bytes, 2**20)} / {fmt(row.peak_reserved_bytes, 2**20)} | "
                f"{'fits' if row.fits_budget else '-'} | {skips} | {audit}"
            )
        if self.performance_winner is not None:
            lines.append(f"Fastest within VRAM budget: {self.performance_winner.mode}")
        lines.append(f"Fastest eligible short test: {self.fastest.mode if self.fastest else 'none'}")
        checks = self.quality_checks or ((self.quality,) if self.quality is not None else ())
        if not checks:
            lines.append("Held-out quality: not evaluated")
        for check in checks:
            low, high = check.confidence_interval
            detail = f"95% interval {low:+.2%} to {high:+.2%}"
            if check.lower_bound is not None:
                detail += f", one-sided 95% lower bound {check.lower_bound:+.2%}"
            lines.append(f"Held-out quality ({check.mode}): {check.status} ({detail})")
        lines.append(f"Recommended: {self.recommended.mode if self.recommended else 'no change recommended'}")
        return "\n".join(lines)


def _compare_quality(evaluate, mode, seeds, margin, *, rule="noninferiority", reference_scores=None):
    def score(candidate, seed):
        with precision_settings(candidate):
            value = float(evaluate(candidate, seed))
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Held-out scores must be finite and between 0 and 1.")
        return value

    if reference_scores is None:
        reference_scores = {}
    rows = []
    for seed in seeds:
        if seed not in reference_scores:
            reference_scores[seed] = score("fp32", seed)
        rows.append((seed, reference_scores[seed], score(mode, seed)))
    if rule == "equivalence":
        interval, status = paired_quality_interval(rows, margin)
        return PrecisionQuality(mode, margin, tuple(rows), interval, status)

    interval, lower = paired_quality_bounds(rows)
    low, high = interval
    if lower > margin:
        status = "better"
    elif low >= -margin and high <= margin:
        status = "within_margin"
    elif lower > -margin:
        status = "noninferior"
    elif high < -margin:
        status = "outside_margin"
    else:
        status = "inconclusive"
    return PrecisionQuality(mode, margin, tuple(rows), interval, status, rule, lower)


def _snapshot_retry_state(model, target, torch):
    # Save each shared buffer once, while retaining its original registrations.
    slots = []
    values = {}
    for module in model.modules():
        for name, buffer in module._buffers.items():
            slots.append((module, name, buffer))
            if buffer is not None and id(buffer) not in values:
                values[id(buffer)] = (buffer, buffer.detach().clone())
    cpu_rng = torch.get_rng_state()
    device_rng = torch.cuda.get_rng_state(target)
    python_rng = random.getstate()

    def restore():
        with torch.no_grad():
            for original, saved in values.values():
                original.copy_(saved)
            for module, name, buffer in slots:
                module._buffers[name] = buffer
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(device_rng, target)
        random.setstate(python_rng)

    return restore


def tune_precision(
    make_run: Callable[[], OneBatchRun],
    *,
    batch_size: int,
    budget_bytes: int,
    device: str = "cuda:0",
    warmup_steps: int = 3,
    measured_steps: int = 10,
    repeats: int = 4,
    seed: int = 42,
    min_gradient_cosine: float | None = None,
    max_relative_gradient_error: float | None = None,
    evaluate_quality: Callable[[PrecisionMode, int], float] | None = None,
    quality_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    quality_margin: float = 0.01,
    quality_rule: _QualityRule = "noninferiority",
) -> PrecisionTuningReport:
    """Screen training precision on a fixed representative batch with fresh state.

    Return the fastest completed mode within the peak reserved budget that
    passes a finite numerical check. Optional limits apply to the minimum
    per-parameter cosine and maximum relative L2 error against strict FP32.
    Setting either limit requires a usable FP32 reference. FP16 retries
    restore registered buffers and the default Python, Torch CPU and selected
    CUDA RNG states. The snapshot and retries are included in timing and VRAM.
    The loss must manage any custom RNGs or external mutable state itself.

    Optional evaluate_quality(mode, seed) returns a held-out score in [0, 1].
    Use matched data, initialization and successful update counts. The callback
    owns training, autocast, RNG seeding and evaluation. Faster eligible
    modes are checked in speed order against strict FP32. By default a
    one-sided 95% lower bound must exceed the negative margin. Set
    quality_rule="equivalence" to require a two-sided interval inside both
    margins. The budget applies to absolute peak PyTorch reserved memory
    during short trials, including allocator reservations present at setup.
    """
    if any(type(v) is not int or v < 1 for v in (batch_size, budget_bytes, measured_steps, repeats)):
        raise ValueError("batch_size, budget_bytes, measured_steps and repeats must be positive integers.")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer.")
    if min_gradient_cosine is not None and not (
        isfinite(min_gradient_cosine) and -1 <= min_gradient_cosine <= 1
    ):
        raise ValueError("min_gradient_cosine must be a finite value in [-1, 1].")
    if max_relative_gradient_error is not None and not (
        isfinite(max_relative_gradient_error) and max_relative_gradient_error >= 0
    ):
        raise ValueError("max_relative_gradient_error must be finite and nonnegative.")
    require_reference = min_gradient_cosine is not None or max_relative_gradient_error is not None
    if not 0 < quality_margin <= 1:
        raise ValueError("quality_margin must be in (0, 1].")
    quality_seeds = tuple(quality_seeds)
    if (len(quality_seeds) < 2 or any(type(s) is not int for s in quality_seeds)
            or len(set(quality_seeds)) != len(quality_seeds)):
        raise ValueError("Supply at least two distinct integer quality seeds.")
    if quality_rule not in ("noninferiority", "equivalence"):
        raise ValueError("quality_rule must be 'noninferiority' or 'equivalence'.")

    import torch

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Precision tuning requires an available CUDA device.")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    records = {mode: [] for mode in _MODES}

    def fresh():
        torch.random.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        run = make_run()
        params = (*run.model.parameters(), *run.model.buffers())
        if any(value.device != target for value in params):
            raise ValueError("Place all model parameters and buffers on the selected CUDA device.")
        if any(p.is_floating_point() and p.dtype != torch.float32 for p in run.model.parameters()):
            raise ValueError("Supply FP32 model weights when comparing precision modes.")
        run.model.train()
        return run

    def backward(run, amp_dtype, scaler):
        run.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = run.loss()
        (scaler.scale(loss) if scaler is not None else loss).backward()
        return loss.detach()

    def factory(mode):
        state = {"status": "ok", "skips": 0, "finite": True, "peak": (None, None)}
        records[mode].append(state)
        run = fresh()
        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(mode)
        scaler = torch.amp.GradScaler("cuda") if mode == "fp16" else None
        calls = 0

        def step():
            nonlocal calls
            if state["status"] == "ok":
                restore = _snapshot_retry_state(run.model, target, torch) if scaler is not None else None
                for _ in range(9):
                    loss = backward(run, amp_dtype, scaler)
                    if scaler is None:
                        run.optimizer.step()
                        break
                    scale = scaler.get_scale()
                    scaler.step(run.optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale:
                        break
                    state["skips"] += 1
                    restore()
                else:
                    state["status"] = "retry limit reached"
                state["finite"] = state["finite"] & loss.isfinite()
                del restore
            calls += 1
            if calls == warmup_steps + measured_steps:
                state["peak"] = (torch.cuda.max_memory_allocated(target), torch.cuda.max_memory_reserved(target))
                if not bool(state["finite"]):
                    state["status"] = "non-finite loss"

        return step

    def gradients(mode):
        with precision_settings(mode) as amp_dtype:
            run = fresh()
            # Unscale FP16 before comparing with FP32. Reduce scale on numerical overflow.
            restore = _snapshot_retry_state(run.model, target, torch) if mode == "fp16" else None
            for scale in ((65536., 4096., 256., 16., 1.) if mode == "fp16" else (None,)):
                scaler = torch.amp.GradScaler("cuda", init_scale=scale) if scale is not None else None
                loss = backward(run, amp_dtype, scaler)
                if scaler is not None:
                    scaler.unscale_(run.optimizer)
                values = {
                    name: p.grad.detach().cpu() for name, p in run.model.named_parameters()
                    if p.grad is not None
                }
                if bool(loss.isfinite()) and values and all(bool(g.isfinite().all()) for g in values.values()):
                    return values
                del values
                if restore is not None:
                    restore()
        return None

    def describe(mode, baseline):
        if mode == "fp32" and baseline is not None:
            # The strict FP32 pass already checked every reference gradient.
            return "finite", 0., 1.
        try:
            candidate = gradients(mode)
        except torch.cuda.OutOfMemoryError:
            return "audit out of memory", None, None
        if candidate is None:
            return "no finite gradients", None, None
        if baseline is None:
            if require_reference:
                return "FP32 reference unavailable for gradient limits", None, None
            return "finite; FP32 reference unavailable", None, None
        if candidate.keys() != baseline.keys():
            return "gradient names differ", None, None
        errors, similarities = [], []
        for name, ref in baseline.items():
            a, b = ref.reshape(-1).double(), candidate[name].reshape(-1).double()
            norm, other_norm = a.norm().item(), b.norm().item()
            errors.append((b - a).norm().item() / max(norm, 1e-5))
            if torch.equal(a, b):
                similarities.append(1.)
            elif norm and other_norm:
                similarities.append(max(-1., min(1., a.dot(b).item() / (norm * other_norm))))
            else:
                similarities.append(0.)
            del a, b
        error, cosine = max(errors), min(similarities)
        failures = []
        if max_relative_gradient_error is not None and error > max_relative_gradient_error:
            failures.append(f"relative L2 exceeds {max_relative_gradient_error:g}")
        if min_gradient_cosine is not None and cosine < min_gradient_cosine:
            failures.append(f"cosine below {min_gradient_cosine:g}")
        return ", ".join(failures) if failures else "finite", error, cosine

    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        capability = torch.cuda.get_device_capability(target)
        supports = {"fp32": True, "fp16": True,
                    "tf32": capability[0] >= 8 and torch.version.hip is None,
                    "bf16": capability[0] >= 8 and torch.cuda.is_bf16_supported()}
        active = tuple(mode for mode in _MODES if supports[mode])
        _, timing = _benchmark_trials(
            factory, active, lambda _: batch_size, device=str(target),
            warmup_steps=warmup_steps, measured_steps=measured_steps, repeats=repeats,
            budget_bytes=None, headroom_bytes=0, counterbalance=True, trial_context=precision_settings,
        )
        try:
            reference = gradients("fp32")
        except torch.cuda.OutOfMemoryError:
            reference = None
        results = []
        for mode in _MODES:
            if mode not in active:
                results.append(PrecisionResult(mode, (), False, "unavailable on this GPU", None, None))
                continue
            trials = []
            for row, measured in zip(timing[mode], records[mode], strict=True):
                status = measured["status"] if row.status == "ok" else row.status
                rate = row.samples_per_second if status == "ok" else None
                trials.append(PrecisionTrial(status, rate, *measured["peak"], measured["skips"]))
            fits = all(row.status == "ok" and row.peak_reserved_bytes is not None
                       and row.peak_reserved_bytes <= budget_bytes for row in trials)
            if fits:
                audit, error, cosine = describe(mode, reference)
            else:
                issue = next((row.status for row in trials if row.status != "ok"), "over reserved VRAM budget")
                audit, error, cosine = issue, None, None
            results.append(PrecisionResult(mode, tuple(trials), fits, audit, error, cosine,
                                           gradient_check_passed=fits and audit.startswith("finite")))

        performance_winner = max((row for row in results if row.fits_budget),
                                 key=lambda row: row.median_samples_per_second, default=None)
        eligible = sorted(
            (row for row in results if row.gradient_check_passed),
            key=lambda row: row.median_samples_per_second, reverse=True,
        )
        fastest = eligible[0] if eligible else None
        recommended = fastest
        quality_checks = []
        if evaluate_quality is not None:
            recommended = None
            reference_scores = {}
            for row in eligible:
                if row.mode == "fp32":
                    recommended = row
                    break
                quality = _compare_quality(
                    evaluate_quality, row.mode, quality_seeds, quality_margin,
                    rule=quality_rule, reference_scores=reference_scores,
                )
                quality_checks.append(quality)
                if quality.passed:
                    recommended = row
                    break

    quality = quality_checks[-1] if quality_checks else None
    return PrecisionTuningReport(str(target), budget_bytes, tuple(results), fastest, recommended, quality,
                                 performance_winner, tuple(quality_checks))
