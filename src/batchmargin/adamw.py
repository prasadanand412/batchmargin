from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Callable, Literal

from .one_batch import OneBatchRun
from .throughput import ThroughputTrial, _benchmark_trials


AdamWVariant = Literal["plain", "foreach", "fused"]
_FLAGS = {
    "plain": {"foreach": False, "fused": False},
    "foreach": {"foreach": True, "fused": False},
    "fused": {"foreach": False, "fused": True},
}
_MIB = 2**20
_MIN_SPEEDUP = 0.05
_NON_FINITE_TRAINING_PATH = "non-finite parameters or AdamW state"


@dataclass(frozen=True)
class AdamWPairedSpeed:
    """Throughput ratios for matched candidate and baseline repeats."""

    ratios: tuple[float, ...]
    min_speedup: float

    @property
    def median_speedup(self) -> float:
        return median(self.ratios) - 1

    @property
    def wins(self) -> int:
        return sum(ratio > 1 and ratio >= 1 + self.min_speedup for ratio in self.ratios)

    @property
    def passed(self) -> bool:
        return len(self.ratios) >= 2 and 3 * self.wins >= 2 * len(self.ratios)


@dataclass(frozen=True)
class AdamWResult:
    variant: AdamWVariant
    trials: tuple[ThroughputTrial, ...]
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None
    updates_match: bool
    verification_issue: str | None = None
    training_path_warning: str | None = None
    paired_speed: AdamWPairedSpeed | None = None
    training_path_non_finite: bool = False

    @property
    def optimizer_flags(self) -> dict[str, bool]:
        return _FLAGS[self.variant].copy()

    @property
    def median_samples_per_second(self) -> float | None:
        rates = [trial.samples_per_second for trial in self.trials if trial.samples_per_second is not None]
        return median(rates) if rates else None


@dataclass(frozen=True)
class AdamWTuningReport:
    device: str
    baseline: AdamWVariant
    results: tuple[AdamWResult, ...]
    recommended: AdamWResult | None

    def summary(self) -> str:
        def memory(value):
            return f"{value / _MIB:.1f}" if value is not None else "unavailable"

        lines = ["AdamW variant | samples/s | peak allocated / reserved MiB | optimizer replay"]
        for row in self.results:
            rate = row.median_samples_per_second
            rate_text = f"{rate:.1f}" if rate is not None else "unavailable"
            status = "matched" if row.updates_match else row.verification_issue
            failures = [trial for trial in row.trials if trial.status != "ok"]
            if failures:
                status = f"{status} ({len(failures)} failed timing trials)"
            lines.append(
                f"{row.variant} | {rate_text} | {memory(row.peak_allocated_bytes)} / "
                f"{memory(row.peak_reserved_bytes)} | {status}"
            )
            if row.training_path_warning:
                status = "failure" if row.training_path_non_finite else "warning"
                lines.append(f"  Training-path {status}: {row.training_path_warning}")
            if row.paired_speed is not None:
                pair = row.paired_speed
                lines.append(
                    f"  Paired speed: {pair.median_speedup:+.1%} median, "
                    f"{pair.wins}/{len(pair.ratios)} rounds with at least {pair.min_speedup:.1%} gain "
                    f"({'pass' if pair.passed else 'below required consistency'})."
                )
        if any(row.variant == self.baseline and row.training_path_non_finite for row in self.results):
            lines.append("No recommendation. Baseline training-path check was non-finite.")
        elif self.recommended is None:
            lines.append(f"Keep {self.baseline}. No verified speedup.")
        else:
            lines.append(f"Switch from {self.baseline} to {self.recommended.variant}.")
        return "\n".join(lines)


def _paired_speed(reference_trials, candidate_trials, min_speedup):
    def rates(trials):
        return {
            trial.repeat: trial.samples_per_second
            for trial in trials
            if trial.status == "ok" and trial.samples_per_second is not None
            and isfinite(trial.samples_per_second) and trial.samples_per_second > 0
        }

    reference, candidate = rates(reference_trials), rates(candidate_trials)
    if len(reference) != len(reference_trials) or len(candidate) != len(candidate_trials):
        return None
    if len(reference) < 2 or reference.keys() != candidate.keys():
        return None
    ratios = tuple(candidate[repeat] / reference[repeat] for repeat in sorted(reference))
    return AdamWPairedSpeed(ratios, min_speedup)


def _recommend(results, baseline):
    reference = next(row for row in results if row.variant == baseline)
    if not reference.updates_match or reference.training_path_non_finite:
        return None
    candidates = [
        row for row in results if row.variant != baseline and row.updates_match
        and not row.training_path_non_finite
        and row.paired_speed is not None and row.paired_speed.passed
    ]
    return max(candidates, key=lambda row: row.paired_speed.median_speedup, default=None)


def tune_adamw(
    make_run: Callable[[], OneBatchRun],
    *,
    batch_size: int,
    baseline: AdamWVariant = "plain",
    device: str = "cuda:0",
    warmup_steps: int = 3,
    measured_steps: int = 10,
    repeats: int = 3,
    verify_steps: int = 3,
    min_speedup: float = _MIN_SPEEDUP,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    seed: int = 42,
) -> AdamWTuningReport:
    """Benchmark AdamW implementations and gate switching on reproduced updates.

    make_run must return a disposable model, fresh AdamW, and scalar loss
    closure for a representative fixed batch. The tuner preserves parameter
    groups and reloads the initial model state before each trial. Make any
    randomness in batch preparation repeatable. The tuner controls Torch RNG.

    Optimizer verification replays the same baseline gradients through
    each variant and compares parameter changes and AdamW state after one and
    verify_steps updates. This uses extra GPU memory outside the benchmark.
    A separate training-path check recomputes gradients for each variant and
    reports finite differences as warnings and rejects non-finite parameters or
    optimizer state. Recommendations require matching replay, completed paired
    rounds, and min_speedup in at least two thirds of pairs.
    Timing includes forward, backward, and the optimizer step. VRAM peaks
    include setup and warmup. Run with an otherwise idle CUDA process.
    """
    if baseline not in _FLAGS:
        raise ValueError("baseline must be plain, foreach, or fused.")
    counts = (batch_size, measured_steps, repeats, verify_steps)
    if any(type(value) is not int or value < 1 for value in counts):
        raise ValueError("batch_size, measured_steps, repeats and verify_steps must be positive integers.")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer.")
    if not all(isfinite(value) and value >= 0 for value in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative.")
    if not isfinite(min_speedup) or min_speedup < 0:
        raise ValueError("min_speedup must be a finite nonnegative fraction.")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA-enabled PyTorch before tuning AdamW.") from exc
    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("AdamW tuning requires an available CUDA device.")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    def reset_rng():
        torch.random.default_generator.manual_seed(seed)
        with torch.cuda.device(target):
            torch.cuda.manual_seed(seed)

    def checked_run():
        run = make_run()
        if type(run.optimizer) is not torch.optim.AdamW or run.optimizer.state:
            raise ValueError("make_run must return a fresh torch.optim.AdamW with no optimizer state.")
        parameters = {id(param): name for name, param in run.model.named_parameters()}
        groups = []
        for group in run.optimizer.param_groups:
            if group["differentiable"]:
                raise ValueError("AdamW tuning requires differentiable=False.")
            if any(param.device != target or id(param) not in parameters for param in group["params"]):
                raise ValueError("AdamW parameters must belong to the disposable model on the selected CUDA device.")
            names = tuple(parameters[id(param)] for param in group["params"])
            options = {key: value for key, value in group.items() if key not in ("params", "foreach", "fused")}
            groups.append((names, options))
        return run, groups

    def cpu_copy(tensor):
        return tensor.detach().to("cpu", copy=True)

    def make_optimizer(variant, parameters):
        return torch.optim.AdamW([
            {**options, "params": [parameters[name] for name in names], **_FLAGS[variant]}
            for names, options in reference_groups
        ], **_FLAGS[variant])

    def setup(variant):
        reset_rng()
        run, groups = checked_run()
        if groups != reference_groups:
            raise ValueError("make_run must return the same AdamW parameter groups and settings each time.")
        run.model.load_state_dict(initial)
        run.model.train()
        parameters = dict(run.model.named_parameters())
        optimizer = make_optimizer(variant, parameters)

        def backward():
            run.model.zero_grad(set_to_none=True)
            run.loss().backward()

        return backward, parameters, optimizer

    def update(name, parameter, optimizer):
        delta = cpu_copy(parameter).sub_(initial[name])
        state = {key: cpu_copy(value) for key, value in optimizer.state.get(parameter, {}).items()}
        return delta, state

    def finite(update_state):
        delta, state = update_state
        return all(torch.isfinite(value).all() for value in (delta, *state.values()))

    def mismatch(name, actual, expected, steps):
        try:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        except AssertionError:
            return f"update or optimizer state differs for {name} after {steps} step(s)"
        return None

    def replay(variant):
        backward, reference, reference_optimizer = setup(baseline)
        candidate = {
            name: reference[name].detach().clone().requires_grad_(reference[name].requires_grad)
            for name in optimized_names
        }
        candidate_optimizer = make_optimizer(variant, candidate)

        for step in range(1, verify_steps + 1):
            backward()
            for name in optimized_names:
                # These unscaled, non-differentiable AdamW variants only read gradients.
                # Clearing the candidate with set_to_none leaves the baseline intact.
                candidate[name].grad = reference[name].grad
            reference_optimizer.step()
            candidate_optimizer.step()
            candidate_optimizer.zero_grad(set_to_none=True)
            if step not in (1, verify_steps):
                continue
            changed = False
            for name in optimized_names:
                expected = update(name, reference[name], reference_optimizer)
                actual = update(name, candidate[name], candidate_optimizer)
                if not finite(actual) or not finite(expected):
                    return "non-finite parameters or AdamW state during optimizer replay"
                changed |= bool(torch.count_nonzero(expected[0]))
                issue = mismatch(name, actual, expected, step)
                del actual, expected
                if issue is not None:
                    return issue
            if not changed:
                return "no reference parameters changed during optimizer replay"
        return None

    def checked_replay(variant):
        try:
            return replay(variant)
        except torch.cuda.OutOfMemoryError:
            return "optimizer replay ran out of memory"
        finally:
            torch.cuda.empty_cache()

    def verify_training_path(variant, steps, expected):
        backward, parameters, optimizer = setup(variant)
        for _ in range(steps):
            backward()
            optimizer.step()
        snapshot = {}
        changed = False
        difference = None
        for name in optimized_names:
            actual = update(name, parameters[name], optimizer)
            if not finite(actual):
                return None, _NON_FINITE_TRAINING_PATH
            changed |= bool(torch.count_nonzero(actual[0]))
            if expected is None:
                snapshot[name] = actual
            elif difference is None:
                difference = mismatch(name, actual, expected[name], steps)
            del actual
        if difference is not None:
            return None, difference
        return (snapshot, None) if changed else (None, "no parameters changed")

    def checked_training_path(variant, steps, expected=None):
        try:
            return verify_training_path(variant, steps, expected)
        except torch.cuda.OutOfMemoryError:
            return None, "out of memory during the training-path check"
        finally:
            torch.cuda.empty_cache()

    peaks = {variant: [] for variant in _FLAGS}

    def timed_factory(variant):
        peaks[variant].append(None)
        backward, _, optimizer = setup(variant)
        calls = 0

        def step():
            nonlocal calls
            backward()
            optimizer.step()
            calls += 1
            if calls == warmup_steps + measured_steps:
                peaks[variant][-1] = (
                    torch.cuda.max_memory_allocated(target), torch.cuda.max_memory_reserved(target),
                )

        return step

    with torch.random.fork_rng(devices=[target.index]), torch.enable_grad(), torch.cuda.device(target):
        reset_rng()
        run, reference_groups = checked_run()
        initial = {
            name: cpu_copy(value) if isinstance(value, torch.Tensor) else deepcopy(value)
            for name, value in run.model.state_dict().items()
        }
        optimized_names = tuple(name for names, _ in reference_groups for name in names)
        del run
        issues = {
            variant: checked_replay(variant) for variant in _FLAGS if variant != baseline
        }
        warnings = {}
        non_finite = set()
        for steps in sorted({1, verify_steps}):
            expected, issue = checked_training_path(baseline, steps)
            if issue is not None:
                if issue == _NON_FINITE_TRAINING_PATH:
                    non_finite.add(baseline)
                    warnings[baseline] = f"reference training-path check: {issue}"
                for variant in _FLAGS:
                    warnings.setdefault(variant, f"reference training-path check: {issue}")
                break
            for variant in _FLAGS:
                if variant == baseline or variant in non_finite:
                    continue
                _, issue = checked_training_path(variant, steps, expected)
                if issue == _NON_FINITE_TRAINING_PATH:
                    non_finite.add(variant)
                    warnings[variant] = issue
                elif issue is not None:
                    warnings.setdefault(variant, issue)
            del expected

        _, trials = _benchmark_trials(
            timed_factory, tuple(_FLAGS), lambda _: batch_size, device=str(target),
            warmup_steps=warmup_steps, measured_steps=measured_steps, repeats=repeats,
            headroom_bytes=0, budget_bytes=None, counterbalance=True,
        )

    results = []
    for variant in _FLAGS:
        measured = [
            item for item, trial in zip(peaks[variant], trials[variant], strict=True)
            if item is not None and trial.status == "ok"
        ]
        results.append(AdamWResult(
            variant, tuple(trials[variant]),
            max((allocated for allocated, _ in measured), default=None),
            max((reserved for _, reserved in measured), default=None),
            issues.get(variant) is None, issues.get(variant), warnings.get(variant),
            _paired_speed(trials[baseline], trials[variant], min_speedup) if variant != baseline else None,
            training_path_non_finite=variant in non_finite,
        ))
    return AdamWTuningReport(str(target), baseline, tuple(results), _recommend(results, baseline))
