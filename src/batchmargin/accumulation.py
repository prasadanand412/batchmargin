from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING, Callable, Iterable, Literal

from .gradient_audit import GradientAudit, GradientComparison, audit_gradients
from .throughput import ThroughputTrial, _benchmark_trials, _ReservedBudgetExceeded

if TYPE_CHECKING:
    from torch import Tensor, nn
    from torch.optim import Optimizer


@dataclass(frozen=True)
class AccumulationResult:
    microbatch_size: int
    microbatch_sizes: tuple[int, ...]
    trials: tuple[ThroughputTrial, ...]
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None
    fits_budget: bool
    gradient_audit: GradientAudit | None = None
    audit_status: str = "not audited"

    @property
    def median_samples_per_second(self) -> float | None:
        rates = [trial.samples_per_second for trial in self.trials if trial.samples_per_second is not None]
        return median(rates) if rates else None


@dataclass(frozen=True)
class AccumulationPlan:
    device: str
    effective_batch_size: int
    budget_bytes: int
    results: tuple[AccumulationResult, ...]
    recommended: AccumulationResult | None
    mode: Literal["throughput", "verified_fit"] = "throughput"

    def summary(self) -> str:
        def fmt(value, divisor=1):
            return "-" if value is None else f"{value / divisor:.1f}"

        lines = [
            f"Effective batch {self.effective_batch_size} | reserved VRAM budget {self.budget_bytes / 2**20:.1f} MiB",
            "Microbatch | steps per update | samples/s | peak allocated / reserved MiB | result",
        ]
        if self.mode == "verified_fit":
            lines.insert(1, "Verified fit | memory probes and gradient audit")
        for row in self.results:
            lines.append(
                f"{row.microbatch_size} | {len(row.microbatch_sizes)} | {fmt(row.median_samples_per_second)} | "
                f"{fmt(row.peak_allocated_bytes, 2**20)} / {fmt(row.peak_reserved_bytes, 2**20)} | {row.audit_status}"
            )
        if self.recommended is None:
            lines.append("No verified microbatch recommendation.")
        else:
            lines.append(f"Recommended microbatch: {self.recommended.microbatch_size}.")
        return "\n".join(lines)


def _compare_cuda_gradients(torch, parameters, expected, *, rtol, atol):
    stats = []
    results = {}
    for name, parameter in parameters.items():
        a, b = parameter.grad, expected.get(name)
        if a is None and b is None:
            continue
        if a is None or b is None:
            status = "missing_candidate" if a is None else "missing_reference"
            results[name] = GradientComparison(name, status)
            continue
        if a.layout != torch.strided or b.layout != torch.strided:
            raise ValueError("Gradient auditing requires dense parameter gradients.")
        dtype = torch.promote_types(torch.float32, torch.promote_types(a.dtype, b.dtype))
        a, b = a.detach().to(dtype), b.to(dtype)
        error = (a - b).abs()
        maximum = error.amax() if error.numel() else error.new_zeros(())
        different = (~torch.isclose(a, b, rtol=rtol, atol=atol)).sum()
        finite = torch.isfinite(a).all() & torch.isfinite(b).all()
        stats.append((name, torch.stack((maximum.double(), different.double(), finite.double()))))
    if stats:
        values = torch.stack([row for _, row in stats]).tolist()
        for (name, _), (error, count, finite) in zip(stats, values, strict=True):
            if not finite:
                results[name] = GradientComparison(name, "non_finite")
            else:
                results[name] = GradientComparison(name, "mismatch" if count else "match", error, int(count))
    return tuple(results[name] for name in parameters if name in results)


def _supports_single_model_audit(model, torch):
    return not any(module._buffers or type(module).get_extra_state is not torch.nn.Module.get_extra_state
                   for module in model.modules())


def _audit_buffer_free_model(make_model, reference, candidate, target, torch, *, rtol, atol):
    # Keep one model and its reference gradients on CUDA.
    model = make_model()
    if not _supports_single_model_audit(model, torch):
        return None
    parameters = dict(model.named_parameters())
    versions = {name: p._version for name, p in parameters.items()}
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(target)
    reference(model)
    reference_peak = torch.cuda.max_memory_allocated(target)
    if (any(module._buffers for module in model.modules())
            or dict(model.named_parameters()).keys() != parameters.keys()
            or any(parameters[name] is not p or p._version != versions[name]
                   for name, p in model.named_parameters())):
        return None
    expected = {name: p.grad.detach() for name, p in parameters.items() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(target)
    candidate(model)
    candidate_peak = torch.cuda.max_memory_allocated(target)
    return GradientAudit(_compare_cuda_gradients(torch, parameters, expected, rtol=rtol, atol=atol),
                         reference_peak, candidate_peak)


def plan_accumulation(
    make_state: Callable[[], tuple[nn.Module, Optimizer]],
    loss_sum: Callable[[nn.Module, int, int], Tensor],
    *,
    effective_batch_size: int,
    microbatch_sizes: Iterable[int],
    budget_bytes: int,
    normalization_weight: float | None = None,
    device: str = "cuda:0",
    warmup_steps: int = 2,
    measured_steps: int = 5,
    repeats: int = 3,
    mode: Literal["throughput", "verified_fit"] = "throughput",
    probe_steps: int = 1,
    seed: int = 42,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> AccumulationPlan:
    """Time and verify one optimizer update per fixed effective batch.

    The loss callback computes the summed loss numerator over the half-open
    slice [start, stop) of the same fixed batch. Dividing every slice by the
    full batch's denominator handles short tails. For weighted examples or
    masked tokens, supply the full batch's sum of weights or valid token count
    as normalization_weight. The default is the number of examples.

    Supply fresh, deterministic model and optimizer state for every trial.
    The budget applies to peak reserved VRAM across setup, warmup, and timed
    updates. Over-budget trials stop after setup, a microbatch forward or
    backward, or the optimizer update. The throughput mode audits in speed order.
    Verified-fit mode starts at the largest supplied size, tries a size at
    most half as large after a memory failure when available, and stops at the
    first verified fit. It runs probe_steps updates per candidate and does
    not rank throughput. Both modes compare full-batch gradients and
    registered buffers before an optimizer update.
    The full-batch audit may exceed budget, but must fit on the CUDA device.
    """
    if any(type(n) is not int or n < 1 for n in (effective_batch_size, budget_bytes, measured_steps, repeats)):
        raise ValueError("Batch size, budget, measured steps and repeats must be positive integers.")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer.")
    if mode not in ("throughput", "verified_fit"):
        raise ValueError("mode must be 'throughput' or 'verified_fit'.")
    if type(probe_steps) is not int or probe_steps < 1:
        raise ValueError("probe_steps must be a positive integer.")
    sizes = tuple(microbatch_sizes)
    if not sizes or any(type(n) is not int or not 1 <= n <= effective_batch_size for n in sizes):
        raise ValueError("Microbatch sizes must be positive integers within the effective batch size.")
    if len(set(sizes)) != len(sizes):
        raise ValueError("Microbatch sizes must be unique.")
    if not all(isfinite(value) and value >= 0 for value in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative.")
    denominator = effective_batch_size if normalization_weight is None else normalization_weight
    if not isfinite(denominator) or denominator <= 0:
        raise ValueError("normalization_weight must be finite and positive.")

    import torch

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Accumulation planning requires an available CUDA device.")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    def reset_rng():
        torch.random.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    def fresh_state():
        reset_rng()
        model, optimizer = make_state()
        if any(value.device != target for value in (*model.parameters(), *model.buffers())):
            raise ValueError("Place model parameters and buffers on the selected CUDA device.")
        return model, optimizer

    ranges = {
        size: tuple((start, min(start + size, effective_batch_size))
                    for start in range(0, effective_batch_size, size))
        for size in set(sizes) | {effective_batch_size}
    }

    def backward(model, size, check_budget=None):
        for start, stop in ranges[size]:
            loss = loss_sum(model, start, stop)
            if check_budget is not None:
                check_budget()
            (loss / denominator).backward()
            del loss
            if check_budget is not None:
                check_budget()

    peaks = {size: [] for size in sizes}
    fast_audit_sizes = set()

    def factory(size):
        peaks[size].append(None)
        remaining = probe_steps if mode == "verified_fit" else warmup_steps + measured_steps

        def check_budget(*, finished=False):
            reserved = torch.cuda.max_memory_reserved(target)
            if finished or reserved > budget_bytes:
                peaks[size][-1] = (torch.cuda.max_memory_allocated(target), reserved)
            if reserved > budget_bytes:
                raise _ReservedBudgetExceeded(reserved, budget_bytes)

        model, optimizer = fresh_state()
        check_budget()
        if mode == "verified_fit" and _supports_single_model_audit(model, torch):
            fast_audit_sizes.add(size)

        def step():
            nonlocal remaining
            optimizer.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            backward(model, size, check_budget)
            optimizer.step()
            remaining -= 1
            check_budget(finished=remaining == 0)

        return step

    def verify(size):
        reference_buffers = {}
        reference_completed = False
        buffers_match = True

        def reference(model):
            nonlocal reference_completed
            reset_rng()
            backward(model, effective_batch_size)
            reference_buffers.update(
                (name, buffer.detach().to("cpu", copy=True)) for name, buffer in model.named_buffers()
            )
            reference_completed = True

        def candidate(model):
            nonlocal buffers_match
            reset_rng()
            backward(model, size)
            current = {name: buffer.detach().cpu() for name, buffer in model.named_buffers()}
            try:
                torch.testing.assert_close(current, reference_buffers, rtol=rtol, atol=atol)
            except AssertionError:
                buffers_match = False

        def make_model():
            return fresh_state()[0]

        audit = None
        if size in fast_audit_sizes:
            try:
                audit = _audit_buffer_free_model(make_model, reference, candidate, target, torch,
                                                 rtol=rtol, atol=atol)
            except torch.cuda.OutOfMemoryError:
                # The conventional CPU reference path can fit when storing
                # gradients on the device cannot.
                pass
        try:
            if audit is None:
                reference_buffers.clear()
                reference_completed = False
                buffers_match = True
                torch.cuda.empty_cache()
                audit = audit_gradients(make_model, reference, candidate, rtol=rtol,
                                        atol=atol, cuda_device=str(target))
        except torch.cuda.OutOfMemoryError:
            return None, "candidate audit OOM" if reference_completed else "full-batch reference OOM"
        finally:
            torch.cuda.empty_cache()
        if not audit.passed:
            return audit, "gradients differ"
        if not buffers_match:
            return audit, "registered buffers differ"
        return audit, "matched"

    def measure(candidates, warmup, steps, rounds, *, clear_before=True):
        _, trials = _benchmark_trials(
            factory, candidates, lambda _: effective_batch_size, device=str(target), warmup_steps=warmup,
            measured_steps=steps, repeats=rounds, budget_bytes=None, headroom_bytes=0,
            counterbalance=True, clear_before=clear_before,
        )
        results = []
        for size in candidates:
            rows = tuple(trials[size])
            if mode == "verified_fit":
                rows = tuple(replace(row, samples_per_second=None) for row in rows)
            measured = [peak for peak in peaks[size] if peak is not None]
            allocated = max((pair[0] for pair in measured), default=None)
            reserved = max((pair[1] for pair in measured), default=None)
            completed = len(measured) == rounds and all(row.status == "ok" for row in rows)
            fits = completed and reserved is not None and reserved <= budget_bytes
            if any(row.status == "oom" for row in rows):
                status = "timing OOM"
            else:
                status = "not audited" if fits else "over budget"
            results.append(AccumulationResult(
                size, tuple(stop - start for start, stop in ranges[size]),
                rows, allocated, reserved, fits, audit_status=status,
            ))
        return results

    def checked(row):
        audit, status = verify(row.microbatch_size)
        return replace(row, gradient_audit=audit, audit_status=status)

    def search_verified_fit():
        remaining = sorted(sizes, reverse=True)
        results = []
        while remaining:
            size = remaining.pop(0)
            # The previous failed probe already cleared the allocator on exit.
            row, = measure((size,), 0, probe_steps, 1, clear_before=not results or results[-1].fits_budget)
            if row.fits_budget:
                row = checked(row)
            results.append(row)
            if row.audit_status == "matched":
                return results, row
            if row.audit_status == "full-batch reference OOM":
                break
            if not row.fits_budget:
                smaller = next((i for i, other in enumerate(remaining) if other <= size // 2), None)
                if smaller is not None:
                    remaining.insert(0, remaining.pop(smaller))
        return results, None

    def search_throughput():
        results = {row.microbatch_size: row for row in measure(sizes, warmup_steps, measured_steps, repeats)}
        eligible = sorted((row for row in results.values() if row.fits_budget),
                          key=lambda row: (-row.median_samples_per_second,
                                           row.peak_reserved_bytes, row.microbatch_size))
        for row in eligible:
            audited = results[row.microbatch_size] = checked(row)
            if audited.audit_status == "matched":
                return results.values(), audited
            if audited.audit_status == "full-batch reference OOM":
                break
        return results.values(), None

    with torch.random.fork_rng(devices=[target.index]), torch.cuda.device(target), torch.enable_grad():
        results, recommendation = search_verified_fit() if mode == "verified_fit" else search_throughput()

    return AccumulationPlan(str(target), effective_batch_size, budget_bytes, tuple(results), recommendation, mode)
