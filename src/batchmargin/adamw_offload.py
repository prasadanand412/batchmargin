from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from ctypes import c_ubyte
from dataclasses import dataclass
from functools import partial
import gc
from hashlib import sha256
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING

from .adamw8bit import _make_optimizer_capture
from .resident import _BudgetExceeded, _memory_cap, _target

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module
    from torch.optim import Optimizer


def offloaded_adamw(
    params, *, offload_tensors: int = 12, lr: float = .001, betas=(.9, .999),
    eps: float = 1e-8, weight_decay: float = .01,
) -> Optimizer:
    """Keep the largest selected tensors' FP32 moments in pinned CPU memory."""
    from ._offloaded_adamw import OffloadedAdamW

    return OffloadedAdamW(params, offload_tensors=offload_tensors, lr=lr, betas=betas,
                          eps=eps, weight_decay=weight_decay)


@dataclass(frozen=True)
class AdamWOffloadRun:
    """A fresh model and callback that accumulates one full update's gradients."""
    model: Module
    backward: Callable[[], Tensor]


@dataclass(frozen=True)
class AdamWOffloadTrial:
    status: str
    samples_per_second: float | None
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    pinned_state_bytes: int


@dataclass(frozen=True)
class AdamWOffloadReport:
    budget_bytes: int
    fused: tuple[AdamWOffloadTrial, ...]
    offload: tuple[AdamWOffloadTrial, ...]
    replay_exact: bool
    fused_reference_reserved_bytes: int | None
    recommended: int | None
    reason: str

    def summary(self) -> str:
        lines = ["AdamW | samples/s | peak allocated / reserved MiB | pinned state MiB | trial status"]
        for name, rows in (("fused", self.fused), ("offload", self.offload)):
            values = [row.samples_per_second for row in rows if row.samples_per_second is not None]
            rate = f"{median(values):,.1f}" if values else "unavailable"
            allocated = max(row.peak_allocated_bytes for row in rows) / 2**20
            reserved = max(row.peak_reserved_bytes for row in rows) / 2**20
            pinned = max(row.pinned_state_bytes for row in rows) / 2**20
            statuses = ", ".join(row.status for row in rows)
            lines.append(f"{name} | {rate} | {allocated:.1f} / {reserved:.1f} | {pinned:.1f} | {statuses}")
        lines.append(self.reason)
        return "\n".join(lines)


class _NonFinite(ValueError):
    pass


def _digest(tensor):
    import torch

    value = tensor.detach().cpu().contiguous()
    if not torch.isfinite(value).all().item():
        raise _NonFinite
    # Read the logical contiguous bytes without copying the whole model into Python.
    size = value.numel() * value.element_size()
    data = (c_ubyte * size).from_address(value.data_ptr()) if size else b""
    return value.shape, value.dtype, sha256(data).digest()


def _snapshot(params, opt):
    return {
        name: (_digest(param), {key: _digest(value) for key, value in opt.state.get(param, {}).items()})
        for name, param in params.items()
    }


def tune_adamw_state_offload(
    make_run: Callable[[Callable[..., Optimizer]], AdamWOffloadRun], *,
    batch_size: int, budget_bytes: int, offload_tensors: int = 12,
    audit_budget_bytes: int | None = None, device: str = "cuda:0", seed: int = 42,
    warmup_steps: int = 2, measured_steps: int = 8, repeats: int = 3, verify_steps: int = 3,
) -> AdamWOffloadReport:
    """Compare capped fused AdamW and selective offload with an exact gradient replay.

    make_run takes an optimizer factory, calls it once with flat parameters and
    matched AdamW options, and supplies a callback that performs forward and
    backward (including accumulation) and returns a scalar loss. The tuner
    zeros gradients and steps the optimizer. Its separate fused reference may
    exceed the timing cap, bounded by audit_budget_bytes when supplied.
    """
    if any(type(n) is not int or n < 1 for n in
           (batch_size, budget_bytes, offload_tensors, measured_steps, repeats, verify_steps)):
        raise ValueError("Batch size, limits and counts must be positive integers.")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer.")
    if audit_budget_bytes is not None and (type(audit_budget_bytes) is not int or audit_budget_bytes <= budget_bytes):
        raise ValueError("audit_budget_bytes must exceed budget_bytes when supplied.")
    import torch

    target = _target(device)
    if torch.cuda.get_allocator_backend() != "native":
        raise ValueError("AdamW state offload tuning requires the native PyTorch CUDA allocator.")

    def fused(params, *, lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=.01):
        return torch.optim.AdamW(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                 fused=True, foreach=False)

    candidate = partial(offloaded_adamw, offload_tensors=offload_tensors)

    def reset():
        gc.collect()
        torch.cuda.synchronize(target)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(target)
        torch.random.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    def prepare(builder):
        factory, instances = _make_optimizer_capture(builder)
        run = make_run(factory)
        if len(instances) != 1:
            raise ValueError("make_run must create one optimizer using the supplied factory.")
        opt = instances[0]
        lookup = {id(param): name for name, param in run.model.named_parameters()}
        parameters = opt.param_groups[0]["params"]
        if (len(opt.param_groups) != 1 or opt.state or any(p.device != target or id(p) not in lookup
                                                           for p in parameters)):
            raise ValueError("Use one fresh optimizer group for parameters of the CUDA model.")
        return run, opt, {lookup[id(p)]: p for p in parameters}

    def step(run, opt):
        opt.zero_grad(set_to_none=True)
        loss = run.backward().detach()
        opt.step()
        return loss

    def timed(builder):
        reset()
        pinned = 0
        rate = None
        try:
            with _memory_cap(budget_bytes, target):
                run, opt, _ = prepare(builder)
                losses = [step(run, opt) for _ in range(warmup_steps)]
                torch.cuda.synchronize(target)
                start = perf_counter()
                losses.extend(step(run, opt) for _ in range(measured_steps))
                torch.cuda.synchronize(target)
                elapsed = perf_counter() - start
                pinned = getattr(opt, "pinned_state_bytes", 0)
                if not opt.state or not torch.stack(losses).isfinite().all().item():
                    status = "invalid_training"
                elif torch.cuda.max_memory_reserved(target) > budget_bytes:
                    status = "over_budget"
                else:
                    status, rate = "ok", batch_size * measured_steps / elapsed
        except torch.cuda.OutOfMemoryError:
            status = "oom"
        except _BudgetExceeded:
            # Preexisting allocations do not establish that fused itself exceeds the budget.
            status = "blocked"
        return AdamWOffloadTrial(status, rate, torch.cuda.max_memory_allocated(target),
                                 torch.cuda.max_memory_reserved(target), pinned)

    def reference():
        reset()
        limit = nullcontext() if audit_budget_bytes is None else _memory_cap(audit_budget_bytes, target)
        with limit:
            run, opt, params = prepare(fused)
            initial = _snapshot(params, opt)
            options = {key: opt.param_groups[0][key] for key in ("lr", "betas", "eps", "weight_decay")}
            history = []
            for _ in range(verify_steps):
                loss = step(run, opt)
                if not torch.isfinite(loss).item() or not opt.state:
                    raise _NonFinite
                grads = {name: p.grad.detach().cpu() for name, p in params.items() if p.grad is not None}
                history.append((grads, _snapshot(params, opt)))
            return initial, options, history, torch.cuda.max_memory_reserved(target)

    def audit(initial, options, history):
        reset()
        with _memory_cap(budget_bytes, target):
            _, opt, params = prepare(candidate)
            if (_snapshot(params, opt) != initial
                    or any(opt.param_groups[0][key] != value for key, value in options.items())):
                return False
            for grads, expected in history:
                opt.zero_grad(set_to_none=True)
                for name, grad in grads.items():
                    params[name].grad = grad.to(target)
                opt.step()
                # D2H copies into pinned optimizer state are asynchronous.
                torch.cuda.synchronize(target)
                if _snapshot(params, opt) != expected:
                    return False
            return bool(opt.pinned_state_bytes) and torch.cuda.max_memory_reserved(target) <= budget_bytes

    builders = (fused, candidate)
    trials = {builder: [] for builder in builders}
    peak = None
    exact = False
    recommendation = None
    with torch.cuda.device(target), torch.random.fork_rng(devices=[target.index]), torch.enable_grad():
        for index in range(repeats):
            for builder in builders if index % 2 == 0 else builders[::-1]:
                trials[builder].append(timed(builder))
        if any(row.status == "ok" for row in trials[fused]):
            reason = "Keep fused AdamW. It fit during a timing trial."
        elif any(row.status not in ("oom", "over_budget") for row in trials[fused]):
            reason = "No recommendation. The fused trials did not establish a memory failure."
        elif any(row.status != "ok" or not row.pinned_state_bytes for row in trials[candidate]):
            reason = "No recommendation. Offload must fit with pinned state in every timing trial."
        else:
            try:
                initial, options, history, peak = reference()
                exact = audit(initial, options, history)
            except (_BudgetExceeded, _NonFinite, torch.cuda.OutOfMemoryError):
                reason = "No recommendation. Exact replay was unavailable."
            else:
                if peak <= budget_bytes:
                    reason = "No recommendation. The fused reference did not exceed the VRAM cap."
                elif not exact:
                    reason = "No recommendation. Weights or AdamW state differed on exact replay."
                else:
                    recommendation = offload_tensors
                    reason = f"Offload {offload_tensors} tensors. Fused exceeded the cap and exact replay matched."
    return AdamWOffloadReport(budget_bytes, tuple(trials[fused]), tuple(trials[candidate]),
                              exact, peak, recommendation, reason)
