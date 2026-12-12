from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING, Callable, Literal

from .gradient_audit import GradientAudit, audit_gradients
from .one_batch import OneBatchRun
from .throughput import ThroughputTrial, _benchmark_trials

if TYPE_CHECKING:
    from torch import memory_format, nn


_Layout = Literal["contiguous", "channels_last"]
_LAYOUTS: tuple[_Layout, ...] = ("contiguous", "channels_last")


@dataclass(frozen=True)
class LayoutResult:
    layout: _Layout
    trials: tuple[ThroughputTrial, ...]
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None
    fits_budget: bool
    gradient_audit: GradientAudit | None
    verification_issue: str | None

    @property
    def memory_format(self) -> memory_format:
        import torch

        return torch.channels_last if self.layout == "channels_last" else torch.contiguous_format

    @property
    def gradients_match(self) -> bool:
        return self.gradient_audit is not None and self.gradient_audit.passed

    @property
    def median_samples_per_second(self) -> float | None:
        rates = [trial.samples_per_second for trial in self.trials if trial.samples_per_second is not None]
        return median(rates) if rates else None


@dataclass(frozen=True)
class LayoutTuningReport:
    device: str
    budget_bytes: int
    results: tuple[LayoutResult, ...]
    recommended: LayoutResult | None

    def summary(self) -> str:
        def memory(value):
            return "unavailable" if value is None else f"{value / 2**20:.1f}"

        lines = [
            f"Layout tuning | reserved VRAM budget {memory(self.budget_bytes)} MiB",
            "Layout | samples/s | peak allocated / reserved MiB | verification",
        ]
        for row in self.results:
            rate = row.median_samples_per_second
            speed = "unavailable" if rate is None else f"{rate:.1f}"
            verdict = "gradients matched" if row.gradients_match else row.verification_issue
            lines.append(f"{row.layout} | {speed} | {memory(row.peak_allocated_bytes)} / "
                         f"{memory(row.peak_reserved_bytes)} | {verdict}")
        if self.recommended is None:
            lines.append("No layout fit the budget and passed verification.")
        else:
            lines.append(f"Recommended: {self.recommended.layout}")
        return "\n".join(lines)


def tune_layout(
    make_run: Callable[[memory_format], OneBatchRun],
    *,
    batch_size: int,
    budget_bytes: int,
    make_audit_run: Callable[[memory_format], OneBatchRun] | None = None,
    device: str = "cuda:0",
    warmup_steps: int = 3,
    measured_steps: int = 10,
    repeats: int = 4,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    seed: int = 42,
) -> LayoutTuningReport:
    """Compare contiguous and channels-last CNN training at one fixed precision.

    Each factory receives the PyTorch memory format and builds a fresh model
    and optimizer. Apply that format to the model and its four-dimensional
    image inputs, and keep precision, data, and other settings identical.
    Each loss call processes a full batch and returns a scalar. If timing
    with a live loader, pass make_audit_run using a reproducible fixed batch.

    Select the fastest median among layouts whose timing trials all fit the
    absolute PyTorch peak reserved memory cap, including setup and warmup.
    Each eligible layout must match contiguous gradients on the audit batch.
    The audit may run a contiguous backward even when its timing exceeded
    the budget. An out-of-memory audit disqualifies the layout being checked.
    """
    if any(type(value) is not int or value < 1 for value in (batch_size, budget_bytes, measured_steps, repeats)):
        raise ValueError("batch_size, budget_bytes, measured_steps and repeats must be positive integers.")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer.")
    if not all(isfinite(value) and value >= 0 for value in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative.")

    import torch

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Layout tuning requires an available CUDA device.")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    formats = {"contiguous": torch.contiguous_format, "channels_last": torch.channels_last}
    peaks: dict[_Layout, list[tuple[int, int] | None]] = {name: [] for name in _LAYOUTS}
    audit_factory = make_run if make_audit_run is None else make_audit_run

    def reset_seed():
        torch.random.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    def fresh_run(factory, layout):
        reset_seed()
        run = factory(formats[layout])
        if any(value.device != target for value in (*run.model.parameters(), *run.model.buffers())):
            raise ValueError("Place all model parameters and buffers on the selected CUDA device.")
        run.model.train()
        return run

    def make_step(layout):
        peaks[layout].append(None)
        run = fresh_run(make_run, layout)
        calls = 0

        def step():
            nonlocal calls
            run.optimizer.zero_grad(set_to_none=True)
            run.loss().backward()
            run.optimizer.step()
            calls += 1
            if calls == warmup_steps + measured_steps:
                peaks[layout][-1] = (
                    torch.cuda.max_memory_allocated(target), torch.cuda.max_memory_reserved(target),
                )

        return step

    def verify(layout: _Layout) -> GradientAudit:
        remaining = iter(("contiguous", layout))
        run: OneBatchRun | None = None

        def make_model() -> nn.Module:
            nonlocal run
            run = fresh_run(audit_factory, next(remaining))
            return run.model

        def backward(model: nn.Module) -> None:
            nonlocal run
            current, run = run, None
            assert current is not None and current.model is model
            reset_seed()
            current.loss().backward()

        return audit_gradients(make_model, backward, backward, rtol=rtol, atol=atol)

    results = []
    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        _, trials = _benchmark_trials(
            make_step, _LAYOUTS, lambda _: batch_size, device=str(target),
            warmup_steps=warmup_steps, measured_steps=measured_steps, repeats=repeats,
            budget_bytes=None, headroom_bytes=0, counterbalance=True,
        )
        for name in _LAYOUTS:
            rows = tuple(trials[name])
            measured = [
                peak for peak, trial in zip(peaks[name], rows, strict=True)
                if peak is not None and trial.status == "ok"
            ]
            allocated = max((peak[0] for peak in measured), default=None)
            reserved = max((peak[1] for peak in measured), default=None)
            complete = len(measured) == repeats
            fits = complete and reserved is not None and reserved <= budget_bytes
            audit, issue = None, None
            if not complete:
                issue = "timing trial ran out of CUDA memory"
            elif not fits:
                issue = "over reserved VRAM budget"
            else:
                try:
                    audit = verify(name)
                    if not audit.passed:
                        issue = "gradient audit failed"
                except torch.cuda.OutOfMemoryError:
                    issue = "gradient audit ran out of CUDA memory"
                finally:
                    torch.cuda.empty_cache()
            results.append(LayoutResult(name, rows, allocated, reserved, fits, audit, issue))

    eligible = [row for row in results if row.fits_budget and row.gradients_match]

    def speed(row: LayoutResult) -> float:
        rate = row.median_samples_per_second
        assert rate is not None
        return rate

    return LayoutTuningReport(str(target), budget_bytes, tuple(results), max(eligible, key=speed, default=None))

