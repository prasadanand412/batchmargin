from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Callable, Literal

if TYPE_CHECKING:
    from torch import nn


GradientStatus = Literal["match", "mismatch", "missing_reference", "missing_candidate", "non_finite"]


@dataclass(frozen=True)
class GradientComparison:
    name: str
    status: GradientStatus
    max_abs_error: float | None = None
    mismatched_elements: int | None = None


@dataclass(frozen=True)
class GradientAudit:
    parameters: tuple[GradientComparison, ...]
    reference_peak_allocated_bytes: int | None = None
    candidate_peak_allocated_bytes: int | None = None

    @property
    def passed(self) -> bool:
        """Require at least one gradient and a match for every compared parameter."""
        return bool(self.parameters) and all(item.status == "match" for item in self.parameters)

    def summary(self) -> str:
        if not self.parameters:
            lines = ["Gradient audit: neither path produced parameter gradients."]
        elif self.passed:
            lines = [f"Gradient audit: matched gradients for {len(self.parameters)} parameters."]
        else:
            lines = ["Gradient audit: gradients differ."]
        for item in self.parameters:
            if item.status == "match":
                continue
            line = f"  {item.name}: {item.status}"
            if item.status == "mismatch":
                line += f" ({item.mismatched_elements} elements, max absolute error {item.max_abs_error:.4g})"
            lines.append(line)
        if self.reference_peak_allocated_bytes is not None and self.candidate_peak_allocated_bytes is not None:
            reference = self.reference_peak_allocated_bytes / 1024**2
            candidate = self.candidate_peak_allocated_bytes / 1024**2
            lines.append(f"CUDA peak allocated: {reference:.1f} MiB reference, {candidate:.1f} MiB candidate.")
        return "\n".join(lines)


def audit_gradients(
    make_model: Callable[[], nn.Module],
    reference_backward: Callable[[nn.Module], None],
    candidate_backward: Callable[[nn.Module], None],
    *,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    cuda_device: str | None = None,
) -> GradientAudit:
    """Compare two backward paths starting from the same model state.

    Use independent, freshly constructed models of the same architecture. The
    callbacks should use the same examples and leave gradients populated before
    any optimizer update. Set the desired train/eval mode in the factory, and
    control stochastic layers and data transformations when checking equivalence.
    Supports dense gradients on CPU and CUDA. The reference state and gradients
    are stored on CPU so the two models need not be on the GPU together.
    Pass cuda_device to reset and read the process-wide PyTorch allocation peak
    around each callback on that device. Run without other GPU work in the same
    process for a meaningful comparison. The peak includes live model and input
    tensors and covers only the forward/backward work done by the callbacks.
    """
    if not all(isfinite(value) and value >= 0 for value in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install PyTorch to audit gradients.") from exc

    target = None
    if cuda_device is not None:
        target = torch.device(cuda_device)
        if target.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("cuda_device must identify an available CUDA device.")
        if target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())

    def run_backward(model, backward):
        if target is None:
            backward(model)
            return None
        if any(tensor.device != target for tensor in model.state_dict().values() if isinstance(tensor, torch.Tensor)):
            raise ValueError("Place the model parameters and buffers on cuda_device.")
        torch.cuda.synchronize(target)
        torch.cuda.reset_peak_memory_stats(target)
        backward(model)
        torch.cuda.synchronize(target)
        return torch.cuda.max_memory_allocated(target)

    def cpu_gradient(parameter, *, copy):
        gradient = parameter.grad
        if gradient is None:
            return None
        if gradient.layout != torch.strided:
            raise ValueError("Gradient auditing requires dense parameter gradients.")
        return gradient.detach().to(device="cpu", copy=copy)

    with torch.enable_grad():
        model = make_model()
        initial_state = model.state_dict()
        initial_state.update({
            name: value.to(device="cpu", copy=True) if isinstance(value, torch.Tensor) else deepcopy(value)
            for name, value in initial_state.items()
        })
        model.zero_grad(set_to_none=True)
        reference_peak = run_backward(model, reference_backward)
        expected = {name: cpu_gradient(parameter, copy=True) for name, parameter in model.named_parameters()}
        del model

        candidate = make_model()
        parameters = dict(candidate.named_parameters())
        if parameters.keys() != expected.keys():
            raise ValueError("make_model must return the same named parameters on both runs.")
        candidate.load_state_dict(initial_state)
        del initial_state
        candidate.zero_grad(set_to_none=True)
        candidate_peak = run_backward(candidate, candidate_backward)

    comparisons = []
    for name, parameter in parameters.items():
        reference = expected.pop(name)
        actual = cpu_gradient(parameter, copy=False)
        if reference is None and actual is None:
            continue
        if actual is None:
            comparisons.append(GradientComparison(name, "missing_candidate"))
        elif reference is None:
            comparisons.append(GradientComparison(name, "missing_reference"))
        elif not torch.isfinite(reference).all() or not torch.isfinite(actual).all():
            comparisons.append(GradientComparison(name, "non_finite"))
        else:
            dtype = torch.promote_types(torch.float32, torch.promote_types(reference.dtype, actual.dtype))
            reference, actual = reference.to(dtype), actual.to(dtype)
            unequal = (~torch.isclose(actual, reference, rtol=rtol, atol=atol)).sum().item()
            error = (actual - reference).abs().max().item() if actual.numel() else 0.0
            comparisons.append(GradientComparison(name, "mismatch" if unequal else "match", error, unequal))
    return GradientAudit(tuple(comparisons), reference_peak, candidate_peak)
