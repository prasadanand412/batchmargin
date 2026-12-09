from dataclasses import dataclass
from math import floor
from statistics import linear_regression
from typing import Callable, Literal


@dataclass(frozen=True)
class Probe:
    status: Literal["ok", "oom", "over_budget"]
    reserved_bytes: int | None
    budget_bytes: int
    allocated_bytes: int | None = None


Check = Callable[[int, str], Probe]


def search_estimate(check: Check, cap: int) -> int:
    """Use four small observations to propose a batch, with a measured fallback."""
    if cap < 1:
        raise ValueError("cap must be at least 1")
    accepted: list[tuple[int, Probe]] = []
    high = cap
    for batch in sorted({min(size, cap) for size in (8, 16, 24, 32)}):
        trial = check(batch, "calibration")
        if trial.status != "ok":
            high = batch - 1
            break
        accepted.append((batch, trial))

    best = accepted[-1][0] if accepted else 0
    if best == high:
        return best

    if len(accepted) >= 2:
        slope, intercept = linear_regression(
            [batch for batch, _ in accepted],
            [trial.reserved_bytes for _, trial in accepted],
        )
        if slope > 0:
            budget = min(trial.budget_bytes for _, trial in accepted)
            candidate = max(best + 1, min(high, floor((budget - intercept) / slope)))
            if check(candidate, "estimated_candidate").status == "ok":
                return candidate
            high = candidate - 1

    return _binary(check, best, high, "fallback")


def search_doubling(check: Check, cap: int) -> int:
    """Double from one, then binary-search between the last fit and first failure."""
    if cap < 1:
        raise ValueError("cap must be at least 1")
    best = 0
    batch = 1
    while check(batch, "doubling").status == "ok":
        best = batch
        if batch == cap:
            return batch
        batch = min(cap, batch * 2)

    return _binary(check, best, batch - 1, "bracket_search")


def _binary(check: Check, best: int, high: int, phase: str) -> int:
    while best < high:
        midpoint = (best + high + 1) // 2
        if check(midpoint, phase).status == "ok":
            best = midpoint
        else:
            high = midpoint - 1
    return best
