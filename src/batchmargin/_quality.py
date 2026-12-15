from math import sqrt
from statistics import mean, stdev
from typing import Literal

QualityStatus = Literal["within_margin", "outside_margin", "inconclusive"]
_T95_FOUR_DF = 2.7764451051977987


def paired_quality_interval(
    rows: list[tuple[int, float, float]], margin: float,
) -> tuple[tuple[float, float], QualityStatus]:
    """Two-sided 95% paired Student t interval for five matched seeds."""
    differences = [candidate - reference for _, reference, candidate in rows]
    center = mean(differences)
    radius = _T95_FOUR_DF * stdev(differences) / sqrt(len(rows))
    low, high = center - radius, center + radius
    if low >= -margin and high <= margin:
        return (low, high), "within_margin"
    if high < -margin or low > margin:
        return (low, high), "outside_margin"
    return (low, high), "inconclusive"
