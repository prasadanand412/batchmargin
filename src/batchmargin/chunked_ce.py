from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import dataclass
import gc
from functools import lru_cache
from math import isfinite, sqrt
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING

from .one_batch import OneBatchRun
from .resident import _BudgetExceeded, _memory_cap, _target

if TYPE_CHECKING:
    from torch import Tensor


@lru_cache(maxsize=1)
def _chunked_loss_function():
    import torch
    from torch.nn import functional as F

    def accumulate_gradient(dx, dw, start, rows, w, labels, derivative, ignore_index, factor):
        valid = labels.ne(ignore_index)
        keys = labels.masked_fill(~valid, 0)[:, None]
        derivative.scatter_add_(1, keys, -valid[:, None].float())
        derivative.mul_(factor * valid[:, None])
        product = derivative.to(rows.dtype)
        if dx is not None:
            dx[start:start + len(rows)].copy_(product @ w)
        if dw is not None:
            dw.add_(product.T @ rows)

    class ChunkedLoss(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, y, chunk_size, ignore_index, precompute_weight):
            count = y.ne(ignore_index).sum()
            loss = torch.zeros((), device=x.device, dtype=torch.float32)
            ctx.precompute = precompute_weight is not None
            if ctx.precompute:
                dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
                dw = torch.zeros_like(w, dtype=torch.float32) if ctx.needs_input_grad[1] else None
                # Apply the valid-token microbatch weight before rounding to BF16.
                factor = loss.new_tensor(precompute_weight) / count.clamp_min(1)
            else:
                ctx.chunk_size, ctx.ignore_index = chunk_size, ignore_index
                ctx.save_for_backward(x, w, y, count)
            with torch.autocast(x.device.type, enabled=False):
                for start in range(0, len(x), chunk_size):
                    rows, labels = x[start:start + chunk_size], y[start:start + chunk_size]
                    logits = F.linear(rows, w).float()
                    loss.add_(F.cross_entropy(logits, labels, reduction="sum", ignore_index=ignore_index))
                    derivative = logits.softmax(-1) if ctx.precompute else None
                    del logits
                    if derivative is not None:
                        accumulate_gradient(dx, dw, start, rows, w, labels, derivative, ignore_index, factor)
                        del derivative
            loss = loss / count
            if ctx.precompute:
                ctx.save_for_backward(dx, dw.to(w.dtype) if dw is not None else None)
                loss = loss * precompute_weight
            return loss

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, scale):
            if ctx.precompute:
                dx, dw = ctx.saved_tensors
                return (
                    dx * scale if dx is not None else None,
                    dw * scale if dw is not None else None,
                    None, None, None, None,
                )
            x, w, y, count = ctx.saved_tensors
            chunk_size, ignore_index = ctx.chunk_size, ctx.ignore_index
            dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
            dw = torch.zeros_like(w, dtype=torch.float32) if ctx.needs_input_grad[1] else None
            factor = scale / count.clamp_min(1)
            with torch.autocast(x.device.type, enabled=False):
                for start in range(0, len(x), chunk_size):
                    rows, labels = x[start:start + chunk_size], y[start:start + chunk_size]
                    derivative = F.linear(rows, w).float().softmax(-1)
                    accumulate_gradient(dx, dw, start, rows, w, labels, derivative, ignore_index, factor)
                    del derivative
            return dx, dw.to(w.dtype) if dw is not None else None, None, None, None, None

    return ChunkedLoss


def _flatten_loss_inputs(
    inputs: Tensor, weight: Tensor, targets: Tensor, ignore_index: int, skip_ignored: bool,
) -> tuple[Tensor, Tensor]:
    import torch

    if (inputs.ndim < 2 or weight.ndim != 2 or inputs.shape[-1] != weight.shape[1]
            or targets.shape != inputs.shape[:-1] or not targets.numel() or not weight.shape[0]):
        raise ValueError("Expected nonempty inputs [..., hidden], weight [classes, hidden], and aligned targets.")
    if (inputs.dtype not in (torch.float32, torch.bfloat16) or weight.dtype != inputs.dtype
            or targets.dtype != torch.long or weight.device != inputs.device or targets.device != inputs.device):
        raise ValueError("Use matching FP32 or BF16 inputs and weight and same-device torch.long targets.")
    flat, labels = inputs.flatten(0, -2), targets.reshape(-1)
    if skip_ignored:
        keep = labels.ne(ignore_index).nonzero(as_tuple=True)[0]
        flat, labels = flat.index_select(0, keep), labels.index_select(0, keep)
    return flat, labels


def _precomputed_chunked_cross_entropy(
    inputs: Tensor, weight: Tensor, targets: Tensor, *,
    chunk_size: int, ignore_index: int, skip_ignored: bool, loss_weight: float,
) -> Tensor:
    flat, labels = _flatten_loss_inputs(inputs, weight, targets, ignore_index, skip_ignored)
    return _chunked_loss_function().apply(flat, weight, labels, chunk_size, ignore_index, loss_weight)


def chunked_linear_cross_entropy(
    inputs: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    chunk_size: int | None = None,
    ignore_index: int = -100,
    skip_ignored: bool = False,
) -> Tensor:
    """Mean FP32 cross-entropy from a bias-free BF16 or FP32 linear head.

    Pass a positive chunk size for first-order gradient recomputation, or
    None for the full-logit reference. Inputs and weight must share a dtype.
    Targets are class indices aligned with the leading input dimensions.
    Ignored targets are excluded from the mean. With skip_ignored, their
    rows are removed before the chunked projection. The chunked path accumulates
    weight gradients in FP32 before casting back to the supplied weight dtype.
    """
    import torch
    from torch.nn import functional as F

    if chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1):
        raise ValueError("chunk_size must be a positive integer or None.")
    if type(skip_ignored) is not bool or (skip_ignored and chunk_size is None):
        raise ValueError("skip_ignored must be a boolean and requires a chunk size when enabled.")
    flat, labels = _flatten_loss_inputs(inputs, weight, targets, ignore_index, skip_ignored)
    if chunk_size is None:
        with torch.autocast(inputs.device.type, enabled=False):
            return F.cross_entropy(F.linear(flat, weight).float(), labels, ignore_index=ignore_index)
    return _chunked_loss_function().apply(flat, weight, labels, chunk_size, ignore_index, None)


@dataclass(frozen=True)
class ChunkedCETrial:
    status: str
    tokens_per_second: float | None
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    loss: float | None


@dataclass(frozen=True)
class ChunkedCEAudit:
    loss: float
    loss_error: float
    relative_gradient_error: float
    relative_update_error: float
    passed: bool


@dataclass(frozen=True)
class ChunkedCEResult:
    chunk_size: int | None
    trials: tuple[ChunkedCETrial, ...]
    audit: ChunkedCEAudit | None = None

    @property
    def fits(self) -> bool:
        return bool(self.trials) and all(row.status == "ok" for row in self.trials)

    @property
    def median_tokens_per_second(self) -> float | None:
        rates = [row.tokens_per_second for row in self.trials if row.tokens_per_second is not None]
        return median(rates) if rates else None


@dataclass(frozen=True)
class ChunkedCEReport:
    budget_bytes: int
    results: tuple[ChunkedCEResult, ...]
    recommended: ChunkedCEResult | None
    issue: str | None = None

    def summary(self) -> str:
        lines = ["Cross-entropy | tokens/s | peak allocated / reserved MiB | gradient / update audit"]
        for result in self.results:
            name = "Standard" if result.chunk_size is None else f"Chunk {result.chunk_size}"
            rate = result.median_tokens_per_second
            speed = f"{rate:.1f}" if rate is not None else "unavailable"
            mem = " / ".join(f"{max(getattr(row, attr) for row in result.trials)/2**20:.1f}"
                             for attr in ("peak_allocated_bytes", "peak_reserved_bytes"))
            audit = result.audit
            marks = ("passed" if audit.passed else "failed") if audit else "unavailable"
            if audit:
                marks += f" (loss {audit.loss:.6f}, {audit.relative_gradient_error:.3%} / {audit.relative_update_error:.3%})"
            failed = sorted({row.status for row in result.trials if row.status != "ok"})
            if failed:
                marks += f" [{', '.join(failed)}]"
            lines.append(f"{name} | {speed} | {mem} | {marks}")
        if self.recommended is None:
            lines.append(self.issue or "No verified chunk recommendation.")
        elif self.recommended.chunk_size is None:
            lines.append("Keep standard cross-entropy.")
        else:
            lines.append(f"Use a {self.recommended.chunk_size}-token chunk.")
        return "\n".join(lines)


def _reset(target):
    import torch

    gc.collect()
    torch.cuda.synchronize(target)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(target)


def _relative(reference, candidate) -> float:
    if reference.keys() != candidate.keys() or not reference:
        return float("inf")
    error = norm = 0.
    for key, a in reference.items():
        b = candidate[key]
        if a.shape != b.shape:
            return float("inf")
        if a is not b:
            error += (b - a).square_().sum(dtype=a.dtype).item()
        norm += a.square().sum(dtype=a.dtype).item()
    if not isfinite(norm):
        return float("inf")
    return sqrt(error / max(norm, 1e-24))


def _time_updates(prepare, target, budget_bytes, warmup_steps, measured_steps, tokens, *, step_context=nullcontext):
    import torch

    _reset(target)
    status, value, elapsed = "ok", None, None
    try:
        with _memory_cap(budget_bytes, target):
            _, step = prepare()
            with step_context():
                for _ in range(warmup_steps):
                    step()
                torch.cuda.synchronize(target)
                start = perf_counter()
                losses = [step() for _ in range(measured_steps)]
                torch.cuda.synchronize(target)
                elapsed = perf_counter() - start
            value = float(losses[-1])
            if not bool(torch.stack(losses).isfinite().all()):
                status, value = "nonfinite_loss", None
    except _BudgetExceeded:
        status = "over_budget"
    except torch.cuda.OutOfMemoryError:
        status = "oom"
    reserved = torch.cuda.max_memory_reserved(target)
    if status == "ok" and reserved > budget_bytes:
        status = "over_budget"
    rate = tokens * measured_steps / elapsed if status == "ok" else None
    return ChunkedCETrial(status, rate, torch.cuda.max_memory_allocated(target), reserved, value)

def _capture_update(prepare, target, audit_budget_bytes):
    import torch

    _reset(target)
    try:
        with (_memory_cap(audit_budget_bytes, target) if audit_budget_bytes is not None else nullcontext()):
            model, step = prepare()
            params = dict(model.named_parameters())
            if not params:
                return None
            original = {name: p.detach().to("cpu", torch.float32, copy=True) for name, p in params.items()}
            loss = float(step())
            grads = {name: p.grad.detach().to("cpu", torch.float32, copy=True)
                     for name, p in params.items() if p.grad is not None}
            changes = {name: p.detach().to("cpu", torch.float32, copy=True).sub_(original[name])
                       for name, p in params.items()}
            return loss, original, grads, changes
    except (_BudgetExceeded, torch.cuda.OutOfMemoryError):
        return None

def _compare_updates(reference, candidate, limits):
    import torch

    loss, initial, grads, changes = candidate
    same_start = initial is reference[1] or initial.keys() == reference[1].keys() and all(
        torch.equal(value, reference[1][name]) for name, value in initial.items()
    )
    errors = (abs(loss - reference[0]), _relative(reference[2], grads), _relative(reference[3], changes))
    passed = same_start and all(error <= limit for error, limit in zip(errors, limits, strict=True))
    return ChunkedCEAudit(loss, *errors, passed)


def tune_chunked_cross_entropy(
    make_run: Callable[[int | None], OneBatchRun],
    chunk_sizes: Iterable[int] = (256, 512, 1024),
    *,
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
) -> ChunkedCEReport:
    """Keep standard loss if it fits, otherwise choose the fastest audited chunk.

    make_run takes a chunk size, with None selecting the full-logit loss. It
    returns disposable model and optimizer state with a loss on the same fixed
    batch. Each timed trial enforces the native allocator cap. Audits compare
    full-model gradients and one optimizer update on that same batch. The
    audit may use a separate, larger cap to measure the standard reference.
    When it is omitted the current allocator limit remains in effect.
    """
    import torch

    sizes = tuple(chunk_sizes)
    if not sizes or any(type(n) is not int or n < 1 for n in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("chunk_sizes must contain distinct positive integers.")
    if any(type(n) is not int or n < 1 for n in (tokens, budget_bytes, measured_steps, repeats)):
        raise ValueError("tokens, budget_bytes, measured_steps and repeats must be positive integers.")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer.")
    if audit_budget_bytes is not None and (type(audit_budget_bytes) is not int or audit_budget_bytes < 1):
        raise ValueError("audit_budget_bytes must be a positive integer.")
    if any(not isfinite(limit) or limit < 0 for limit in (loss_atol, max_gradient_error, max_update_error)):
        raise ValueError("Audit tolerances must be finite and nonnegative.")
    target = _target(device)

    def seed_trial(number):
        torch.random.default_generator.manual_seed(seed + number)
        torch.cuda.manual_seed(seed + number)

    def update(run):
        run.optimizer.zero_grad(set_to_none=True)
        loss = run.loss()
        loss.backward()
        run.optimizer.step()
        return loss.detach()

    def prepare(chunk):
        run = make_run(chunk)
        return run.model, lambda: update(run)

    def timing(chunk, repeat):
        seed_trial(repeat)
        return _time_updates(lambda: prepare(chunk), target, budget_bytes, warmup_steps, measured_steps, tokens)

    def audit(chunk):
        seed_trial(0)
        return _capture_update(lambda: prepare(chunk), target, audit_budget_bytes)

    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        baseline = ChunkedCEResult(None, tuple(timing(None, repeat) for repeat in range(repeats)))
        if baseline.fits:
            return ChunkedCEReport(budget_bytes, (baseline,), baseline)
        if any(row.status not in ("ok", "over_budget", "oom") for row in baseline.trials):
            return ChunkedCEReport(budget_bytes, (baseline,), None, "Standard loss failed its numerical check.")
        reference = audit(None)
        if reference is None or not isfinite(reference[0]) or not reference[2]:
            return ChunkedCEReport(budget_bytes, (baseline,), None,
                                   "The full-logit audit could not run on the same batch. No verified recommendation.")
        baseline = ChunkedCEResult(None, baseline.trials, ChunkedCEAudit(reference[0], 0., 0., 0., True))
        timing_rows = {size: [] for size in sizes}
        for repeat in range(repeats):
            offset = repeat % len(sizes)
            for size in sizes[offset:] + sizes[:offset]:
                timing_rows[size].append(timing(size, repeat))
        results = [baseline]
        for size in sizes:
            rows = tuple(timing_rows[size])
            metrics = None
            if all(row.status == "ok" for row in rows):
                candidate = audit(size)
                if candidate is not None:
                    metrics = _compare_updates(reference, candidate, (loss_atol, max_gradient_error, max_update_error))
                    del candidate
            results.append(ChunkedCEResult(size, rows, metrics))
    candidates = (row for row in results if row.fits and row.audit is not None and row.audit.passed)
    chosen = max(candidates, key=lambda row: row.median_tokens_per_second, default=None)
    return ChunkedCEReport(budget_bytes, tuple(results), chosen)
