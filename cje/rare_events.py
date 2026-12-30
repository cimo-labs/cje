"""Rates of rare yes/no outcomes from reviews drawn at random within strata.

The calibrated estimators take their standard error from the variation among the
labelled outcomes. When the outcome is rare, a stratum's reviews often contain no
positive at all, that variation is zero, and the interval comes out too narrow. The
functions here build the interval from each stratum's own binomial limits, which
stay wide when no positive was found.
"""

from dataclasses import dataclass
from numbers import Real
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


@dataclass(frozen=True)
class RateStratum:
    """One stratum's rows, random reviews and Jeffreys interval for its rate."""

    name: Any
    n: int
    n_reviewed: int
    n_positive: int
    rate: float
    ci: Tuple[float, float]


@dataclass(frozen=True)
class StratifiedRateResult:
    """Result of `stratified_rate_ci`.

    There is no standard error: the interval is asymmetric for a rare outcome, and
    estimate ± 1.96 SE is the calculation that fails there.
    """

    estimate: float
    ci: Tuple[float, float]
    alpha: float
    strata: Tuple[RateStratum, ...]

    @property
    def n(self) -> int:
        return sum(s.n for s in self.strata)

    @property
    def n_reviewed(self) -> int:
        return sum(s.n_reviewed for s in self.strata)

    def summary(self) -> str:
        """The rate and interval, then what each stratum contributed."""
        lines = [
            f"Rate: {self.estimate:.2%} ({1 - self.alpha:.0%} CI "
            f"[{self.ci[0]:.2%}, {self.ci[1]:.2%}], "
            f"{self.n_reviewed} of {self.n} rows reviewed)"
        ]
        lines += [
            f"  {s.name}: {s.n_positive} of {s.n_reviewed} reviews positive, "
            f"{s.n} rows"
            for s in self.strata
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class RateDifference:
    """Candidate rate minus baseline rate, with its interval."""

    estimate: float
    ci: Tuple[float, float]
    alpha: float


def _review_labels(labels: Union[ArrayLike, Sequence[Any]]) -> np.ndarray:
    """0/1 labels as floats, with NaN for rows nobody reviewed."""
    if np.ma.is_masked(labels):
        raise ValueError("labels has masked entries; use NaN or None for unreviewed")
    raw = np.asarray(labels, dtype=object)
    if raw.ndim != 1 or not raw.size:
        raise ValueError("labels must be a nonempty one-dimensional array")
    if any(isinstance(value, (str, bytes)) for value in raw):
        raise ValueError("labels must be 0, 1, NaN or None, not text")
    values = raw.astype(float)
    reviewed = values[~np.isnan(values)]
    if not np.all((reviewed == 0) | (reviewed == 1)):
        raise ValueError(
            "labels must be 0 or 1, with NaN or None for unreviewed rows; for a "
            "graded outcome use calibrated_mean_ci or analyze_dataset"
        )
    return np.asarray(values, dtype=float)


def _stratum_codes(
    strata: Optional[Union[ArrayLike, Sequence[Any]]], n: int
) -> Tuple[Tuple[Any, ...], np.ndarray]:
    """Stratum names in order of first appearance, and each row's code."""
    if strata is None:
        return ("all rows",), np.zeros(n, dtype=np.int64)
    if np.ma.is_masked(strata):
        raise ValueError("strata has masked entries; every row needs a stratum")
    raw = np.asarray(strata, dtype=object)
    if raw.shape != (n,):
        raise ValueError("strata must contain one value per label, unreviewed included")
    names = [v.item() if isinstance(v, np.generic) else v for v in raw]
    if any(name is None or name != name for name in names):
        raise ValueError("strata has missing values; every row needs a stratum")
    code_of = {name: code for code, name in enumerate(dict.fromkeys(names))}
    return tuple(code_of), np.array([code_of[name] for name in names], dtype=np.int64)


def _jeffreys(positive: int, reviewed: int, alpha: float) -> Tuple[float, float]:
    a, b = positive + 0.5, reviewed - positive + 0.5
    lower = 0.0 if positive == 0 else float(stats.beta.ppf(alpha / 2, a, b))
    upper = 1.0 if positive == reviewed else float(stats.beta.ppf(1 - alpha / 2, a, b))
    return lower, upper


def stratified_rate_ci(
    labels: Union[ArrayLike, Sequence[Any]],
    strata: Optional[Union[ArrayLike, Sequence[Any]]] = None,
    *,
    alpha: float = 0.05,
) -> StratifiedRateResult:
    """Estimate how often a yes/no outcome happens, however few positives were found.

    Pass one row per independent unit (for example, one transcript), including the
    rows nobody reviewed. `strata` is what decided the review rate, usually a judge's
    or scanner's flag, known for every row. Within each stratum the reviewed rows must
    be a random sample. Review rates may differ between strata, and either a fixed
    number of reviews or an independent draw per row is fine. Omit `strata` when the
    reviews are one random sample of all rows.

    The estimate weights each stratum's reviewed rate by its share of rows. The
    interval combines each stratum's Jeffreys binomial limits by the MOVER method
    (method of variance estimates recovery) and adds the sampling variance of the
    shares. It targets the rate in the process that generated the rows, so it is
    conservative for the rate among these particular rows.

    The judge only sets the strata: a poor judge widens the interval and does not bias
    the estimate. Two to five strata with at least 20 reviews each work well. Many
    small strata make the lower limit too high.

    Several rows from one task or conversation are not independent, and the interval
    does not account for that. Keep one per task.

    Args:
        labels: 1 if the outcome happened, 0 if not, NaN or None if not reviewed.
        strata: One hashable value per row, fixed before the reviews.
        alpha: 1 minus the confidence level.

    Returns:
        StratifiedRateResult. Compare two of them with `rate_difference_ci`.
    """
    if (
        isinstance(alpha, (bool, np.bool_))
        or not isinstance(alpha, Real)
        or not 0 < alpha < 1
    ):
        raise ValueError("alpha must be a probability strictly between zero and one")
    alpha = float(alpha)
    values = _review_labels(labels)
    names, codes = _stratum_codes(strata, len(values))
    reviewed = ~np.isnan(values)

    unreviewed = [
        name for code, name in enumerate(names) if not np.any(reviewed[codes == code])
    ]
    if unreviewed:
        raise ValueError(
            f"no reviewed rows in strata {unreviewed}: their rate is unknown. Review "
            "a random sample of each stratum, or merge strata before reviewing."
        )

    rows = []
    for code, name in enumerate(names):
        member = codes == code
        n_reviewed = int(np.sum(member & reviewed))
        n_positive = int(np.sum(values[member & reviewed]))
        rows.append(
            RateStratum(
                name=name,
                n=int(np.sum(member)),
                n_reviewed=n_reviewed,
                n_positive=n_positive,
                rate=n_positive / n_reviewed,
                ci=_jeffreys(n_positive, n_reviewed, alpha),
            )
        )

    share = np.array([s.n for s in rows]) / len(values)
    rate = np.array([s.rate for s in rows])
    lower, upper = np.array([s.ci for s in rows]).T
    estimate = float(share @ rate)
    z = float(stats.norm.ppf(1 - alpha / 2))
    from_shares = z**2 * float(share @ (rate - estimate) ** 2) / len(values)
    below = np.sqrt(np.sum((share * (rate - lower)) ** 2) + from_shares)
    above = np.sqrt(np.sum((share * (upper - rate)) ** 2) + from_shares)
    return StratifiedRateResult(
        estimate=estimate,
        ci=(max(0.0, float(estimate - below)), min(1.0, float(estimate + above))),
        alpha=alpha,
        strata=tuple(rows),
    )


def rate_difference_ci(
    candidate: StratifiedRateResult, baseline: StratifiedRateResult
) -> RateDifference:
    """Candidate rate minus baseline rate, from separately drawn reviews.

    Combines the two intervals by the same MOVER method. It treats the two estimates as
    independent, which is conservative when both were run on the same tasks and
    their outcomes tend to agree.
    """
    if candidate.alpha != baseline.alpha:
        raise ValueError("both rates must use the same alpha")
    difference = candidate.estimate - baseline.estimate
    below = np.hypot(
        candidate.estimate - candidate.ci[0], baseline.ci[1] - baseline.estimate
    )
    above = np.hypot(
        candidate.ci[1] - candidate.estimate, baseline.estimate - baseline.ci[0]
    )
    return RateDifference(
        estimate=difference,
        ci=(float(difference - below), float(difference + above)),
        alpha=candidate.alpha,
    )
