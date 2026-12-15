from math import sqrt
from statistics import mean, stdev
from typing import Literal

QualityStatus = Literal["within_margin", "outside_margin", "inconclusive"]
# Student t quantiles for 1 to 30 degrees of freedom, rounded for display.
# Using the last entry for larger samples is conservative.
_T_QUANTILES = (
    (6.313751514800932, 12.7062047364321),
    (2.919985580355516, 4.302652729696142),
    (2.353363434801826, 3.182446305284263),
    (2.131846786326649, 2.776445105197799),
    (2.015048373333023, 2.570581835636314),
    (1.943180280515302, 2.446911851144969),
    (1.894578605061305, 2.364624251592784),
    (1.859548037522842, 2.306004135204166),
    (1.833112932653633, 2.262157162854099),
    (1.812461122810733, 2.228138851964939),
    (1.795884818703669, 2.200985160082949),
    (1.782287555649159, 2.178812829663418),
    (1.770933395986799, 2.160368656461013),
    (1.761310135774856, 2.144786687916927),
    (1.753050355692555, 2.131449545559323),
    (1.74588367627624, 2.119905299221011),
    (1.739606726075067, 2.109815577833181),
    (1.734063606617535, 2.10092204024096),
    (1.729132811521367, 2.093024054408263),
    (1.724718242920786, 2.085963447265836),
    (1.720742902811877, 2.079613844727662),
    (1.717144374380242, 2.073873067904015),
    (1.713871527747047, 2.068657610419041),
    (1.710882079909428, 2.063898561628021),
    (1.708140761251899, 2.059538552753294),
    (1.705617919759273, 2.055529438642871),
    (1.703288445722126, 2.051830516480283),
    (1.701130934265931, 2.048407141795244),
    (1.699127026533497, 2.045229642132703),
    (1.697260886593957, 2.042272456301237),
)


def paired_quality_bounds(rows: list[tuple[int, float, float]]) -> tuple[tuple[float, float], float]:
    """Return a two-sided 95% interval and a one-sided 95% lower bound."""
    differences = [candidate - reference for _, reference, candidate in rows]
    center = mean(differences)
    standard_error = stdev(differences) / sqrt(len(rows))
    one_sided, two_sided = _T_QUANTILES[min(len(rows) - 2, len(_T_QUANTILES) - 1)]
    radius = two_sided * standard_error
    return (center - radius, center + radius), center - one_sided * standard_error


def paired_quality_interval(
    rows: list[tuple[int, float, float]], margin: float,
) -> tuple[tuple[float, float], QualityStatus]:
    """Classify a two-sided 95% paired Student t interval against the margin."""
    (low, high), _ = paired_quality_bounds(rows)
    if low >= -margin and high <= margin:
        return (low, high), "within_margin"
    if high < -margin or low > margin:
        return (low, high), "outside_margin"
    return (low, high), "inconclusive"
