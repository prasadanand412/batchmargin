from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Literal, TYPE_CHECKING

from ._quality import QualityStatus, paired_quality_interval
from .chunked_ce import _capture_update, _reset, _time_updates
from .resident import _BudgetExceeded, _memory_cap, _target

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module
    from torch.optim import Optimizer

AttentionBackend = Literal["default", "cudnn"]
_BACKENDS = ("default", "cudnn")


def attention_backend(backend: AttentionBackend):
    """Use PyTorch's current backend selection or force cuDNN SDPA in this scope."""
    if backend == "default":
        return nullcontext()
    if backend == "cudnn":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(SDPBackend.CUDNN_ATTENTION)
    raise ValueError("backend must be 'default' or 'cudnn'.")


@dataclass(frozen=True)
class AttentionBackendRun:
    """Disposable training state and a callable that performs one optimizer update."""

    model: Module
    optimizer: Optimizer
    step: Callable[[], Tensor]


@dataclass(frozen=True)
class AttentionBackendTrial:
    status: str
    samples_per_second: float | None
    peak_allocated_bytes: int
    peak_reserved_bytes: int


@dataclass(frozen=True)
class AttentionBackendAudit:
    gradient_mismatches: tuple[str, ...]
    update_mismatches: tuple[str, ...]


@dataclass(frozen=True)
class AttentionBackendQuality:
    scores: tuple[tuple[int, float, float], ...]
    updates_per_seed: int
    interval: tuple[float, float]
    status: QualityStatus


@dataclass(frozen=True)
class AttentionBackendReport:
    budget_bytes: int
    default: tuple[AttentionBackendTrial, ...]
    cudnn: tuple[AttentionBackendTrial, ...]
    median_speedup: float | None
    speed_wins: int
    quality: AttentionBackendQuality | None
    audit: AttentionBackendAudit | None
    recommended: AttentionBackend | None
    issue: str | None = None

    def summary(self) -> str:
        lines = ["Attention | samples/s | peak allocated / reserved MiB | trial statuses"]
        for name, trials in (("default", self.default), ("cudnn", self.cudnn)):
            rates = [trial.samples_per_second for trial in trials if trial.samples_per_second is not None]
            speed = f"{median(rates):,.1f}" if rates else "unavailable"
            allocated = max(trial.peak_allocated_bytes for trial in trials) / 2**20
            reserved = max(trial.peak_reserved_bytes for trial in trials) / 2**20
            lines.append(f"{name} | {speed} | {allocated:.1f} / {reserved:.1f} | "
                         + ", ".join(trial.status for trial in trials))
        if self.median_speedup is not None:
            lines.append(f"Paired cuDNN speed change: {self.median_speedup:+.1%}; "
                         f"{self.speed_wins}/{len(self.cudnn)} cleared the speed threshold.")
        if self.quality:
            low, high = self.quality.interval
            lines.append(f"Held-out macro AP: {self.quality.status}; "
                         f"95% paired interval [{low * 100:+.3f}, {high * 100:+.3f}] percentage points.")
        if self.audit is None:
            lines.append("Gradient and update audit unavailable.")
        elif self.audit.gradient_mismatches or self.audit.update_mismatches:
            lines.append(f"Audit warning: {len(self.audit.gradient_mismatches)} gradient and "
                         f"{len(self.audit.update_mismatches)} update tensors differed beyond tolerance.")
        else:
            lines.append("Gradients and updates matched within tolerance.")
        if self.issue:
            lines.append(self.issue)
        lines.append(f"Recommended: {self.recommended or 'none'}.")
        return "\n".join(lines)


def _sdpa_unavailable(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return "no available kernel" in message or "no viable backend" in message


def _tensor_mismatches(reference, candidate, rtol, atol):
    import torch

    mismatches = []
    for name in sorted(reference.keys() | candidate.keys()):
        expected, actual = reference.get(name), candidate.get(name)
        if expected is None or actual is None or expected.shape != actual.shape:
            mismatches.append(name)
            continue
        expected, actual = expected.flatten(), actual.flatten()
        norm = expected.norm().item()
        if norm >= 1e-5:
            actual_norm = actual.norm().item()
            cosine = actual.dot(expected).item() / (actual_norm * norm) if actual_norm else 0.
            matches = (actual - expected).norm().item() <= rtol * norm and cosine >= .995
        else:
            matches = bool(torch.allclose(actual, expected, rtol=0., atol=atol))
        if not matches:
            mismatches.append(name)
    return tuple(mismatches)


def _run_quality(make_run, evaluate_ap, seeds, updates, budget, target):
    import torch

    rows = []
    for index, seed in enumerate(seeds):
        scores = {}
        for backend in (_BACKENDS if index % 2 == 0 else _BACKENDS[::-1]):
            _reset(target)
            with _memory_cap(budget, target):
                run, step = make_run(backend, seed)
                with attention_backend(backend):
                    losses = [step() for _ in range(updates)]
                if not bool(torch.stack(losses).isfinite().all()):
                    raise ValueError("Held-out training must produce finite losses.")
                with torch.inference_mode():
                    score = float(evaluate_ap(run.model, seed))
                if not isfinite(score) or not 0. <= score <= 1.:
                    raise ValueError("Held-out macro AP must be finite and between 0 and 1.")
                if torch.cuda.max_memory_reserved(target) > budget:
                    raise _BudgetExceeded("Held-out run exceeded the VRAM cap.")
                scores[backend] = score
                del run, step, losses
        rows.append((seed, scores["default"], scores["cudnn"]))
    interval, status = paired_quality_interval(rows, .01)
    return AttentionBackendQuality(tuple(rows), updates, interval, status)


def tune_attention_backend(
    make_run: Callable[[AttentionBackend, int], AttentionBackendRun],
    *,
    samples_per_update: int,
    budget_bytes: int,
    evaluate_ap: Callable[[Module, int], float] | None = None,
    quality_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    quality_updates: int = 80,
    make_audit_run: Callable[[AttentionBackend, int], AttentionBackendRun] | None = None,
    warmup_steps: int = 2,
    measured_steps: int = 6,
    repeats: int = 4,
    min_speedup: float = .05,
    audit_rtol: float = .05,
    audit_atol: float = 1e-6,
    seed: int = 42,
    device: str = "cuda:0",
) -> AttentionBackendReport:
    """Benchmark default attention and forced cuDNN on paired training runs.

    The factory receives the mode and a seed. Return fresh state, identical
    starting weights and optimizer state, and the same batch stream within a
    pair. The step must make exactly one optimizer update and return a scalar
    loss tensor. Successful updates without loss-scaling skips are required.
    The optional audit factory can replay a later matched checkpoint.

    Evaluation uses the caller's normal attention settings on both models.
    The evaluator must use the same held-out examples and score definition.
    A two-sided 95% paired interval inside +/- .01 AP is required to recommend
    cuDNN. Finite gradient and update disagreements are reported as warnings.
    """
    import torch

    if any(type(n) is not int or n < 1 for n in (samples_per_update, budget_bytes, measured_steps, quality_updates)):
        raise ValueError("Sample count, budget, measured steps and quality updates must be positive integers.")
    if type(warmup_steps) is not int or warmup_steps < 0 or type(repeats) is not int or repeats < 3:
        raise ValueError("Use nonnegative warmup_steps and at least three paired repeats.")
    if any(not isfinite(n) or n < 0. for n in (min_speedup, audit_rtol, audit_atol)):
        raise ValueError("Speed and audit thresholds must be finite and nonnegative.")
    seeds = tuple(quality_seeds)
    if evaluate_ap is not None and (len(set(seeds)) != len(seeds) or len(seeds) < 2
                                    or any(type(n) is not int for n in seeds)):
        raise ValueError("Provide at least two distinct integer seeds for held-out evaluation.")
    target = _target(device)
    trials = {backend: [] for backend in _BACKENDS}
    quality, audit, issue = None, None, None

    def prepare(backend, run_seed, factory=make_run):
        torch.random.default_generator.manual_seed(run_seed)
        torch.cuda.manual_seed(run_seed)
        run = factory(backend, run_seed)
        updates = 0

        def count_update(*_):
            nonlocal updates
            updates += 1

        run.optimizer.register_step_post_hook(count_update)

        def step():
            before = updates
            loss = run.step()
            if updates != before + 1:
                raise ValueError("Each step must perform exactly one optimizer update.")
            return loss.detach().reshape(())

        return run, step

    def timed(backend, repeat):
        def build():
            run, step = prepare(backend, seed + repeat)
            return run.model, step

        try:
            row = _time_updates(build, target, budget_bytes, warmup_steps, measured_steps, samples_per_update,
                                step_context=lambda: attention_backend(backend))
            return AttentionBackendTrial(row.status, row.tokens_per_second, row.peak_allocated_bytes,
                                         row.peak_reserved_bytes)
        except RuntimeError as exc:
            if backend == "cudnn" and _sdpa_unavailable(exc):
                status = "unavailable"
            elif backend == "cudnn" and "CUDNN_STATUS_ALLOC_FAILED" in str(exc):
                status = "oom"
            else:
                raise
            return AttentionBackendTrial(status, None, torch.cuda.max_memory_allocated(target),
                                         torch.cuda.max_memory_reserved(target))

    observed = False

    def snapshot(backend):
        def build():
            run, step = prepare(backend, seed, make_audit_run or make_run)

            def traced_step():
                nonlocal observed
                with attention_backend(backend), torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]
                ) as trace:
                    loss = step()
                observed = any(event.key == "aten::_scaled_dot_product_cudnn_attention_backward"
                               for event in trace.key_averages())
                return loss

            return run.model, traced_step if backend == "cudnn" else step

        try:
            return _capture_update(build, target, budget_bytes)
        except RuntimeError as exc:
            if backend == "cudnn" and (_sdpa_unavailable(exc) or "CUDNN_STATUS_ALLOC_FAILED" in str(exc)):
                return None
            raise

    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        for repeat in range(repeats):
            for backend in (_BACKENDS if repeat % 2 == 0 else _BACKENDS[::-1]):
                trials[backend].append(timed(backend, repeat))

        ratios = tuple(b.samples_per_second / a.samples_per_second
                       for a, b in zip(trials["default"], trials["cudnn"], strict=True)
                       if a.status == b.status == "ok")
        wins = sum(ratio > 1. and ratio >= 1. + min_speedup for ratio in ratios)
        recommended = "default" if all(row.status == "ok" for row in trials["default"]) else None
        if all(row.status == "ok" for row in trials["cudnn"]):
            baseline, candidate = snapshot("default"), snapshot("cudnn")
            if baseline is not None and candidate is not None:
                _, before_a, grads_a, updates_a = baseline
                _, before_b, grads_b, updates_b = candidate
                if before_a.keys() != before_b.keys() or any(
                    not torch.equal(value, before_b[key]) for key, value in before_a.items()
                ):
                    raise ValueError("Audit runs must start from identical model parameters.")
                if grads_a and grads_b and isfinite(baseline[0]) and isfinite(candidate[0]):
                    audit = AttentionBackendAudit(
                        _tensor_mismatches(grads_a, grads_b, audit_rtol, audit_atol),
                        _tensor_mismatches(updates_a, updates_b, audit_rtol, audit_atol),
                    )
                del before_a, before_b, grads_a, grads_b, updates_a, updates_b
            del baseline, candidate

        if len(ratios) != repeats:
            issue = "Both modes must complete every paired trial under the VRAM cap."
        elif 3 * wins < 2 * repeats:
            issue = "cuDNN did not clear the speed threshold in at least two thirds of trials."
        elif audit is None or not observed:
            issue = "The audit could not compare updates and verify cuDNN SDPA backward execution."
        elif evaluate_ap is None:
            issue = "Held-out macro AP was not evaluated."
        else:
            try:
                quality = _run_quality(prepare, evaluate_ap, seeds, quality_updates, budget_bytes, target)
            except (_BudgetExceeded, torch.cuda.OutOfMemoryError):
                issue = "Held-out training or evaluation exceeded the VRAM budget or ran out of memory."
            except RuntimeError as exc:
                if _sdpa_unavailable(exc) or "CUDNN_STATUS_ALLOC_FAILED" in str(exc):
                    issue = "cuDNN could not complete the held-out run."
                else:
                    raise
            else:
                if quality.status == "within_margin":
                    recommended = "cudnn"
                else:
                    issue = "cuDNN did not pass the one-point held-out macro AP gate."

    return AttentionBackendReport(budget_bytes, tuple(trials["default"]), tuple(trials["cudnn"]),
                                  median(ratios) - 1. if ratios else None, wins, quality, audit, recommended, issue)
