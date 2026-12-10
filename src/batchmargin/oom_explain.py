from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from .memory_profile import TrainingMemoryProfile
from .oom_replay import OOMReplayReport, ReplayConfig


_AMOUNT = r"([0-9]+(?:\.[0-9]+)?)\s*(bytes?|[KMGT]iB|B)\b"
_FACTORS = {"B": 1, "BYTE": 1, "BYTES": 1, "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4}


@dataclass(frozen=True)
class OOMExplanation:
    requested_bytes: int | None
    free_bytes: int | None
    verified_alternatives: tuple[ReplayConfig, ...]
    original_reproduced: bool | None
    memory_profile: TrainingMemoryProfile | None = None
    torch_allocated_bytes: int | None = None
    torch_reserved_unallocated_bytes: int | None = None

    def summary(self) -> str:
        if self.original_reproduced is False:
            return "The original workload completed during replay."
        lines = []
        if self.requested_bytes is not None:
            lines.append(f"The allocator could not provide {self.requested_bytes / 1024**2:.2f} MiB.")
        if self.free_bytes is not None:
            lines.append(f"The error reported {self.free_bytes / 1024**2:.2f} MiB free on the device.")
        if self.torch_allocated_bytes is not None:
            lines.append(f"PyTorch reported {self.torch_allocated_bytes / 1024**2:.2f} MiB allocated.")
        if self.torch_reserved_unallocated_bytes is not None:
            lines.append(
                f"PyTorch reported {self.torch_reserved_unallocated_bytes / 1024**2:.2f} MiB reserved and unallocated."
            )
        if not lines:
            lines.append("The error did not include a recognized allocation size or free-memory value.")
        if self.memory_profile is not None:
            lines.append(self.memory_profile.summary())
        if self.verified_alternatives:
            for config in self.verified_alternatives:
                lines.append(f"Completed replay: shape {config.shape}, {config.precision}.")
        elif self.original_reproduced:
            lines.append("No tested alternative completed.")
        return "\n".join(lines)


def explain_oom(
    failure: str | BaseException | OOMReplayReport, *, memory_profile: TrainingMemoryProfile | None = None,
) -> OOMExplanation:
    """Summarize recorded OOM facts and successful replays without estimating categories."""
    if isinstance(failure, OOMReplayReport):
        message = failure.original.oom_message or ""
        alternatives = failure.fitted_alternatives
        reproduced = failure.original.status == "oom"
    else:
        message = str(failure)
        alternatives = ()
        reproduced = None

    def size(pattern):
        match = re.search(pattern, message, flags=re.IGNORECASE)
        return round(Decimal(match[1]) * _FACTORS[match[2].upper()]) if match else None

    return OOMExplanation(
        size(r"Tried to allocate\s+" + _AMOUNT),
        size(r"of which\s+" + _AMOUNT + r"\s+is free"),
        alternatives, reproduced, memory_profile,
        size(_AMOUNT + r"\s+is allocated by PyTorch"),
        size(_AMOUNT + r"\s+is reserved by PyTorch but unallocated"),
    )
