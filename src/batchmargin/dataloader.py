from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import median
from time import perf_counter
from typing import Callable, Iterable, Literal

from .throughput import ThroughputTrial, benchmark_throughput


@dataclass(frozen=True)
class LoaderConfig:
    num_workers: int
    pin_memory: bool = False

    def __post_init__(self):
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError("num_workers must be a nonnegative integer")


@dataclass(frozen=True)
class LoaderTrial:
    throughput: ThroughputTrial
    mean_batch_wait_seconds: float | None


@dataclass(frozen=True)
class LoaderResult:
    config: LoaderConfig
    trials: tuple[LoaderTrial, ...]

    @property
    def median_samples_per_second(self) -> float | None:
        rates = [item.throughput.samples_per_second for item in self.trials if item.throughput.samples_per_second is not None]
        return median(rates) if rates else None

    @property
    def median_batch_wait_seconds(self) -> float | None:
        waits = [item.mean_batch_wait_seconds for item in self.trials if item.mean_batch_wait_seconds is not None]
        return median(waits) if waits else None


@dataclass(frozen=True)
class LoaderDiagnosis:
    status: Literal["loader_improvement", "inconclusive"]
    baseline_config: LoaderConfig | None = None
    compared_config: LoaderConfig | None = None
    throughput_gain_fraction: float | None = None


@dataclass(frozen=True)
class LoaderReport:
    configurations: tuple[LoaderResult, ...]

    @property
    def best_result(self) -> LoaderResult | None:
        eligible = [
            result for result in self.configurations
            if result.trials and all(item.throughput.status == "ok" for item in result.trials)
            and result.median_samples_per_second is not None
        ]
        return max(eligible, key=lambda item: item.median_samples_per_second, default=None)

    @property
    def best_config(self) -> LoaderConfig | None:
        result = self.best_result
        return result.config if result else None

    @property
    def diagnosis(self) -> LoaderDiagnosis:
        """Compare the first loader setting with the best fully verified one."""
        best = self.best_result
        if not self.configurations or best is None:
            return LoaderDiagnosis("inconclusive")
        baseline = self.configurations[0]
        inherited = (baseline.config, best.config)
        if best is baseline or min(len(best.trials), len(baseline.trials)) < 2:
            return LoaderDiagnosis("inconclusive", *inherited)
        for result in (baseline, best):
            if any(
                trial.throughput.status != "ok" or trial.throughput.samples_per_second is None
                or trial.mean_batch_wait_seconds is None
                for trial in result.trials
            ):
                return LoaderDiagnosis("inconclusive", *inherited)
        baseline_rates = [item.throughput.samples_per_second for item in baseline.trials]
        best_rates = [item.throughput.samples_per_second for item in best.trials]
        baseline_waits = [item.mean_batch_wait_seconds for item in baseline.trials]
        best_waits = [item.mean_batch_wait_seconds for item in best.trials]
        if min(best_rates) > max(baseline_rates) and max(best_waits) < min(baseline_waits):
            gain = median(best_rates) / median(baseline_rates) - 1
            return LoaderDiagnosis("loader_improvement", *inherited, gain)
        return LoaderDiagnosis("inconclusive", *inherited)


def benchmark_dataloader(
    make_loader: Callable[[LoaderConfig], Iterable],
    make_step: Callable[[], Callable[[object], None]],
    configs: Iterable[LoaderConfig],
    *,
    batch_size: int,
    device: str = "cuda:0",
    warmup_steps: int = 3,
    measured_steps: int = 10,
    repeats: int = 3,
    budget_bytes: int | None = None,
    headroom_bytes: int = 0,
) -> LoaderReport:
    """Time host batch wait and end-to-end CUDA throughput for each setting.

    The factory must return a fresh loader with at least warmup_steps +
    measured_steps full batches. The step callback receives the CPU batch
    and handles its transfer and processing. Use drop_last for fixed batch
    sizes. Host wait measures time in next(), which can overlap GPU work.
    The optional memory budget and headroom apply to each CUDA trial.
    """
    configurations = tuple(configs)
    if not configurations or len(set(configurations)) != len(configurations):
        raise ValueError("configs must contain unique loader settings")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    results: dict[LoaderConfig, list[LoaderTrial]] = {config: [] for config in configurations}

    def measure(config, repeat):
        waits: list[float] = []

        def factory(_):
            iterator = iter(make_loader(config))
            step = make_step()
            calls = 0

            def timed_step():
                nonlocal calls
                start = perf_counter()
                try:
                    batch = next(iterator)
                except StopIteration as exc:
                    raise ValueError("The loader must yield enough full batches for warmup and measurement.") from exc
                if calls >= warmup_steps:
                    waits.append(perf_counter() - start)
                calls += 1
                step(batch)

            return timed_step

        report = benchmark_throughput(
            factory, [batch_size], device=device, warmup_steps=warmup_steps,
            measured_steps=measured_steps, repeats=1,
            budget_bytes=budget_bytes, headroom_bytes=headroom_bytes,
        )
        trial = replace(report.batches[0].trials[0], repeat=repeat)
        wait = sum(waits) / measured_steps if trial.seconds is not None else None
        return LoaderTrial(trial, wait)

    for repeat in range(repeats):
        offset = repeat % len(configurations)
        for config in configurations[offset:] + configurations[:offset]:
            results[config].append(measure(config, repeat + 1))

    return LoaderReport(tuple(LoaderResult(config, tuple(results[config])) for config in configurations))
