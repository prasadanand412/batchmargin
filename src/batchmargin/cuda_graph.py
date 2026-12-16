from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import gc
from math import ceil, isfinite
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING

from .resident import _BudgetExceeded, _cpu_snapshot, _memory_cap, _target

if TYPE_CHECKING:
    from torch import Tensor
    from torch import device as TorchDevice
    from torch.nn import Module
    from torch.optim import Optimizer

    _Batch = tuple[Tensor, ...]
    _Step = Callable[[_Batch], None]


def _check_batch(batch: _Batch, example: _Batch, device: TorchDevice) -> int:
    import torch

    if not isinstance(batch, tuple) or len(batch) != len(example) or not batch:
        raise ValueError("Expected a nonempty tuple of CUDA batch tensors.")
    for value, template in zip(batch, example):
        if (not isinstance(value, torch.Tensor) or value.ndim < 1 or value.device != device
                or value.layout != torch.strided or value.requires_grad
                or value.dtype != template.dtype or value.shape[1:] != template.shape[1:]):
            raise ValueError("Batch dtype, trailing dimensions and CUDA device must match the capture example.")
    rows = len(batch[0])
    if not 0 < rows <= len(example[0]) or any(len(value) != rows for value in batch):
        raise ValueError("Batch tensors must share a positive row count within the captured batch size.")
    return rows


def _warm(step: _Step, batches: Iterable[_Batch], example: _Batch, device: TorchDevice, stream) -> int:
    import torch

    stream.wait_stream(torch.cuda.current_stream(device))
    count = 0
    try:
        with torch.cuda.stream(stream):
            for batch in batches:
                _check_batch(batch, example, device)
                step(batch)
                count += 1
    finally:
        torch.cuda.current_stream(device).wait_stream(stream)
    return count


def _capture(step: _Step, example: _Batch, stream, device: TorchDevice) -> tuple[_Step, float]:
    import torch

    torch.cuda.synchronize(device)
    start = perf_counter()
    fixed = tuple(value.clone() for value in example)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step(fixed)
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start

    def execute(batch: _Batch) -> None:
        rows = _check_batch(batch, example, device)
        if rows < len(fixed[0]):
            step(batch)
            return
        for destination, source in zip(fixed, batch):
            destination.copy_(source)
        graph.replay()

    return execute, elapsed


@contextmanager
def cuda_graph_step(
    train_step: _Step,
    example: _Batch,
    warmup_batches: Iterable[_Batch],
    *,
    budget_bytes: int,
    device: str = "cuda:0",
) -> Iterator[_Step]:
    """Run real warmup updates, then yield a captured step with short-batch fallback.

    The example sets the full batch size. Warmup consumes the supplied batches
    and advances training state. Supply a graph-safe step with preallocated
    gradients, a capturable optimizer, and CUDA-only training effects. Call the
    returned step sequentially on the entry stream and inside this context.
    The native allocator cap covers live PyTorch allocations on the device.
    """
    import torch

    if type(budget_bytes) is not int or budget_bytes < 1:
        raise ValueError("budget_bytes must be a positive integer.")
    target = _target(device)
    _check_batch(example, example, target)
    with torch.cuda.device(target), torch.enable_grad(), _memory_cap(budget_bytes, target):
        consumer = torch.cuda.current_stream(target)
        stream = torch.cuda.Stream(device=target)
        count = _warm(train_step, warmup_batches, example, target, stream)
        if not count:
            raise ValueError("Supply at least one real warmup batch.")
        execute, _ = _capture(train_step, example, stream, target)

        def within_context(batch):
            if execute is None:
                raise RuntimeError("CUDA Graph steps must run inside the cuda_graph_step context.")
            if torch.cuda.current_stream(target) != consumer:
                raise RuntimeError("Run CUDA Graph steps on the entry stream.")
            execute(batch)

        try:
            yield within_context
        finally:
            try:
                consumer.synchronize()
            finally:
                execute = None


@dataclass(frozen=True)
class CUDAGraphTrial:
    status: str
    samples_per_second: float | None
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    capture_seconds: float
    seconds_per_update: float | None
    short_batches: int
    issue: str | None = None


@dataclass(frozen=True)
class CUDAGraphReport:
    eager: tuple[CUDAGraphTrial, ...]
    graph: tuple[CUDAGraphTrial, ...]
    budget_bytes: int
    min_speedup: float
    ratios: tuple[float, ...]
    break_even_updates: tuple[int | None, ...]
    updates_match: bool | None

    @property
    def wins(self) -> int:
        return sum(ratio >= 1 + self.min_speedup for ratio in self.ratios)

    @property
    def recommends_graph(self) -> bool:
        return (self.updates_match is True and len(self.ratios) == len(self.eager) == len(self.graph) >= 3
                and 3 * self.wins >= 2 * len(self.ratios))

    def summary(self) -> str:
        lines = ["CUDA execution | median samples/s | peak allocated / reserved MiB | median capture ms"]
        for mode, trials in (("Eager", self.eager), ("Graph", self.graph)):
            rates = [trial.samples_per_second for trial in trials if trial.samples_per_second is not None]
            rate = f"{median(rates):.1f}" if rates else "unavailable"
            allocated = max(trial.peak_allocated_bytes for trial in trials) / 2**20
            reserved = max(trial.peak_reserved_bytes for trial in trials) / 2**20
            capture = 1000 * median(trial.capture_seconds for trial in trials)
            lines.append(f"{mode} | {rate} | {allocated:.1f} / {reserved:.1f} | {capture:.2f}")
            for issue in sorted({row.issue or row.status for row in trials if row.status != "ok"}):
                lines.append(f"  {issue}")
        if self.ratios:
            lines.append(f"Paired gain {median(self.ratios)-1:+.1%}. "
                         f"{self.wins}/{len(self.ratios)} pairs cleared {self.min_speedup:.1%}.")
        estimates = [steps for steps in self.break_even_updates if steps is not None]
        if estimates:
            lines.append(f"Capture break-even in faster pairs ranged from {min(estimates)} to {max(estimates)} updates.")
        audit = {True: "matched", False: "differed", None: "unavailable"}
        lines.append(f"Training state {audit[self.updates_match]}.")
        lines.append("Use CUDA Graph replay." if self.recommends_graph else "Keep eager execution.")
        return "\n".join(lines)


def _finite(state) -> bool:
    import torch

    if isinstance(state, torch.Tensor):
        return bool(state.isfinite().all())
    if isinstance(state, dict):
        return all(_finite(value) for value in state.values())
    if isinstance(state, (tuple, list)):
        return all(_finite(value) for value in state)
    return isfinite(state) if isinstance(state, float) else True


def tune_cuda_graph(
    make_state: Callable[[], tuple[Module, Optimizer]],
    make_batches: Callable[[], Iterable[_Batch]],
    train_step: Callable[[Module, Optimizer, _Batch], None],
    *,
    budget_bytes: int,
    warmup_steps: int = 8,
    measured_steps: int = 32,
    repeats: int = 6,
    min_speedup: float = 0.05,
    seed: int = 42,
    device: str = "cuda:0",
) -> CUDAGraphReport:
    """Compare eager and captured CUDA updates on the same ordered batches.

    make_state returns disposable training state and make_batches yields
    ordered CUDA tensors, beginning with a full-size batch. Each iterator
    supplies warmup_steps plus measured_steps updates. Use capturable training
    operations and a step that zeros existing gradient buffers in place.
    The audit compares final parameters, buffers and optimizer state per pair.
    """
    import torch

    if any(type(v) is not int or v < 1 for v in (budget_bytes, warmup_steps, measured_steps)):
        raise ValueError("budget_bytes, warmup_steps and measured_steps must be positive integers.")
    if type(repeats) is not int or repeats < 3:
        raise ValueError("Use at least three paired repeats.")
    if not isfinite(min_speedup) or min_speedup <= 0:
        raise ValueError("min_speedup must be a finite positive fraction.")
    target = _target(device)

    def trial(mode, repeat, stream):
        from itertools import chain, islice

        gc.collect()
        torch.cuda.synchronize(target)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(target)
        torch.random.default_generator.manual_seed(seed + repeat)
        torch.cuda.manual_seed(seed + repeat)
        capture_seconds, elapsed, seen, short = 0., None, 0, 0
        state, issue, status = None, None, "ok"

        try:
            with _memory_cap(budget_bytes, target):
                module, optimizer = make_state()
                batches = iter(make_batches())
                example = next(batches, None)
                if example is None:
                    raise ValueError("The batch factory yielded no batches.")
                _check_batch(example, example, target)

                def step(batch):
                    train_step(module, optimizer, batch)

                warmup = islice(chain((example,), batches), warmup_steps)
                count = _warm(step, warmup, example, target, stream)
                if count != warmup_steps:
                    raise ValueError("The batch factory supplied too few warmup batches.")
                execute = step
                if mode == "graph":
                    try:
                        execute, capture_seconds = _capture(step, example, stream, target)
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except RuntimeError as exc:
                        return CUDAGraphTrial("capture_failed", None, torch.cuda.max_memory_allocated(target),
                                              torch.cuda.max_memory_reserved(target), 0., None, 0, str(exc)), None
                torch.cuda.synchronize(target)
                n_full = len(example[0])
                started = perf_counter()
                index = 0
                for index, batch in enumerate(islice(batches, measured_steps), 1):
                    if mode == "eager":
                        _check_batch(batch, example, target)
                    execute(batch)
                    rows = len(batch[0])
                    seen += rows
                    short += rows < n_full
                torch.cuda.synchronize(target)
                elapsed = perf_counter() - started
                if seen == 0 or index != measured_steps:
                    raise ValueError("The batch factory supplied too few measured batches.")
                if mode == "graph" and short == measured_steps:
                    status, issue = "unavailable", "No full-size measured batch replayed the graph."
                state = _cpu_snapshot(module, optimizer), seen, short
        except _BudgetExceeded as exc:
            status, issue = "over_budget", str(exc)
        except torch.cuda.OutOfMemoryError:
            status, issue = "oom", "CUDA ran out of memory under the trial cap."
        allocated = torch.cuda.max_memory_allocated(target)
        reserved = torch.cuda.max_memory_reserved(target)
        if status == "ok" and reserved > budget_bytes:
            status, issue = "over_budget", "The trial exceeded its peak reserved VRAM budget."
        return CUDAGraphTrial(status, seen / elapsed if status == "ok" else None, allocated, reserved,
                              capture_seconds, elapsed / measured_steps if status == "ok" else None, short, issue), state

    eager, graph, ratios, break_even, matches = [], [], [], [], []
    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        stream = torch.cuda.Stream(device=target)
        for repeat in range(repeats):
            order = ("eager", "graph") if repeat % 2 == 0 else ("graph", "eager")
            trials = {mode: trial(mode, repeat, stream) for mode in order}
            host, a = trials["eager"]
            replay, b = trials["graph"]
            eager.append(host)
            graph.append(replay)
            if host.status == replay.status == "ok":
                try:
                    torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)
                    matches.append(_finite(a) and _finite(b))
                except AssertionError:
                    matches.append(False)
                ratios.append(replay.samples_per_second / host.samples_per_second)
                saved = host.seconds_per_update - replay.seconds_per_update
                break_even.append(ceil(replay.capture_seconds / saved) if saved > 0 else None)
    return CUDAGraphReport(tuple(eager), tuple(graph), budget_bytes, min_speedup, tuple(ratios),
                           tuple(break_even), all(matches) if matches else None)
