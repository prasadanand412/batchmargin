from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Callable, Literal

if TYPE_CHECKING:
    from torch import Tensor, nn
    from torch.optim import Optimizer


@dataclass(frozen=True)
class OneBatchRun:
    """Disposable training state and a loss closure capturing one fixed batch."""

    model: nn.Module
    optimizer: Optimizer
    loss: Callable[[], Tensor]


@dataclass(frozen=True)
class ParameterCheck:
    name: str
    trainable: bool
    in_optimizer: bool
    received_gradient: bool
    changed: bool


OneBatchStatus = Literal[
    "completed", "non_finite_loss", "detached_loss", "no_parameter_gradients", "non_finite_gradients"
]


@dataclass(frozen=True)
class OneBatchReport:
    losses: tuple[float, ...]
    steps_completed: int
    parameters: tuple[ParameterCheck, ...]
    stop_reason: OneBatchStatus
    non_finite_parameters: tuple[str, ...] = ()

    @property
    def observed_loss_change(self) -> float | None:
        """Return last minus first observed loss for a completed run with at least two losses."""
        if self.stop_reason != "completed" or len(self.losses) < 2:
            return None
        difference = self.losses[-1] - self.losses[0]
        return difference if isfinite(difference) else None

    @property
    def relative_loss_drop(self) -> float | None:
        """Return the observed decrease relative to the absolute first loss."""
        change = self.observed_loss_change
        if change is None or self.losses[0] == 0:
            return None
        relative = -change / abs(self.losses[0])
        return relative if isfinite(relative) else None

    @property
    def trainable_without_gradients(self) -> tuple[str, ...]:
        """Return trainable parameters never reached by backward during a completed check."""
        if self.stop_reason != "completed" or not self.steps_completed:
            return ()
        return tuple(item.name for item in self.parameters if item.trainable and not item.received_gradient)

    @property
    def missing_from_optimizer(self) -> tuple[str, ...]:
        """Return trainable parameters that received gradients but were omitted."""
        return tuple(
            item.name for item in self.parameters
            if item.trainable and item.received_gradient and not item.in_optimizer
        )


def check_one_batch(make_run: Callable[[], OneBatchRun], *, steps: int = 30) -> OneBatchReport:
    """Train a fresh model on one fixed batch and check its parameter updates.

    The loss closure computes a scalar loss. This function owns zeroing gradients,
    backward, and the optimizer step. It updates the model supplied by the factory.
    Weights are compared before and after the run using CPU snapshots.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install PyTorch to run the one-batch check.") from exc

    run = make_run()
    run.model.train()
    parameters = dict(run.model.named_parameters())
    before = {
        name: parameter.detach().to(device="cpu", copy=True)
        for name, parameter in parameters.items()
    }
    optimizer_ids = {
        id(parameter)
        for group in run.optimizer.param_groups
        for parameter in group["params"]
    }
    losses: list[float] = []
    received: set[str] = set()
    completed = 0
    stop_reason: OneBatchStatus = "completed"
    non_finite_parameters: tuple[str, ...] = ()

    with torch.enable_grad():
        for _ in range(steps):
            run.optimizer.zero_grad(set_to_none=True)
            run.model.zero_grad(set_to_none=True)
            loss = run.loss()
            if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                raise ValueError("The loss closure must return a scalar tensor.")
            value = loss.detach().item()
            losses.append(value)
            if not isfinite(value):
                stop_reason = "non_finite_loss"
                break
            if not loss.requires_grad:
                stop_reason = "detached_loss"
                break
            loss.backward()
            gradients = {
                name: parameter.grad for name, parameter in parameters.items()
                if parameter.grad is not None
            }
            if not gradients:
                stop_reason = "no_parameter_gradients"
                break
            received.update(gradients)
            invalid = set()
            device_checks = {}
            for name, gradient in gradients.items():
                if gradient.is_sparse:
                    gradient = gradient.coalesce().values()
                elif gradient.layout != torch.strided:
                    gradient = gradient.values()
                finite = torch.isfinite(gradient).all()
                if finite.device.type == "cpu":
                    if not finite.item():
                        invalid.add(name)
                else:
                    device_checks.setdefault(finite.device, []).append((name, finite))

            # Transfer one vector of flags per device instead of synchronizing per gradient.
            for checks in device_checks.values():
                names, flags = zip(*checks, strict=True)
                statuses = torch.stack(flags).tolist()
                invalid.update(name for name, finite in zip(names, statuses, strict=True) if not finite)
            if invalid:
                stop_reason = "non_finite_gradients"
                non_finite_parameters = tuple(name for name in gradients if name in invalid)
                break
            run.optimizer.step()
            completed += 1

    checks = tuple(
        ParameterCheck(
            name=name,
            trainable=parameter.requires_grad,
            in_optimizer=id(parameter) in optimizer_ids,
            received_gradient=name in received,
            changed=not torch.equal(before[name], parameter.detach().cpu()),
        )
        for name, parameter in parameters.items()
    )
    return OneBatchReport(tuple(losses), completed, checks, stop_reason, non_finite_parameters)
