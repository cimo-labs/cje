"""Rates of rare outcomes: interval coverage, and warnings from the calibrated routes.

Coverage scenarios are a scanner that flags transcripts, with a fixed number of random
reviews among flagged and unflagged ones. The usual stratified interval
(estimate ± 1.96 SE) covers 62% to 91% of the time in these scenarios, because the
unflagged reviews often contain no missed case.
"""

import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
from scipy import stats

from cje import analyze_dataset, rate_difference_ci, stratified_rate_ci
from cje.array_api import calibrated_mean_ci

N_ROWS = 1000
REPLICATES = 1500


def _draw(
    rng: np.random.Generator,
    rate: float,
    caught: float,
    false_alarm: float,
    reviews: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Labels (NaN if unreviewed) and flags for one simulated run."""
    bad = rng.random(N_ROWS) < rate
    flag = rng.random(N_ROWS) < np.where(bad, caught, false_alarm)
    labels = np.full(N_ROWS, np.nan)
    for members, n in zip((flag, ~flag), reviews):
        rows = np.flatnonzero(members)
        chosen = rng.choice(rows, min(n, rows.size), replace=False)
        labels[chosen] = bad[chosen]
    return labels, flag


@pytest.mark.parametrize(
    "rate,caught,false_alarm,reviews",
    [
        (0.02, 0.85, 0.05, (40, 160)),
        (0.02, 0.60, 0.05, (40, 160)),
        (0.02, 0.60, 0.05, (25, 25)),
        (0.005, 0.60, 0.05, (40, 160)),
        (0.10, 0.85, 0.08, (75, 125)),
        (0.30, 0.80, 0.10, (100, 100)),
    ],
)
def test_interval_covers_the_true_rate(
    rate: float, caught: float, false_alarm: float, reviews: Tuple[int, int]
) -> None:
    rng = np.random.default_rng(7)
    estimates, covered = [], []
    for _ in range(REPLICATES):
        result = stratified_rate_ci(*_draw(rng, rate, caught, false_alarm, reviews))
        estimates.append(result.estimate)
        covered.append(result.ci[0] <= rate <= result.ci[1])
    # Monte Carlo SE of a 95% coverage at 1,500 replicates is 0.6 points.
    assert np.mean(covered) >= 0.93
    assert np.mean(estimates) == pytest.approx(
        rate, abs=4 * np.std(estimates) / np.sqrt(REPLICATES)
    )


def test_difference_covers_and_rarely_separates_equal_rates() -> None:
    rng = np.random.default_rng(11)
    covered, separated = [], []
    for _ in range(REPLICATES):
        base = stratified_rate_ci(*_draw(rng, 0.02, 0.6, 0.05, (40, 160)))
        same = stratified_rate_ci(*_draw(rng, 0.02, 0.6, 0.05, (40, 160)))
        worse = stratified_rate_ci(*_draw(rng, 0.08, 0.6, 0.05, (40, 160)))
        null = rate_difference_ci(same, base)
        separated.append(null.ci[0] > 0 or null.ci[1] < 0)
        change = rate_difference_ci(worse, base)
        covered.append(change.ci[0] <= 0.06 <= change.ci[1])
    assert np.mean(covered) >= 0.93
    assert np.mean(separated) <= 0.05


def test_one_stratum_is_the_jeffreys_interval() -> None:
    labels = [1.0] * 3 + [0.0] * 97 + [None] * 900
    result = stratified_rate_ci(labels)
    assert result.estimate == pytest.approx(0.03)
    assert result.ci == pytest.approx(stats.beta.ppf([0.025, 0.975], 3.5, 97.5))
    assert (result.n, result.n_reviewed) == (1000, 100)


def test_no_positive_found_still_leaves_an_upper_limit() -> None:
    reviewed = [stratified_rate_ci([0] * n).ci for n in (50, 200, 1000)]
    assert [lower for lower, _ in reviewed] == [0.0, 0.0, 0.0]
    uppers = [upper for _, upper in reviewed]
    assert uppers[0] > uppers[1] > uppers[2] > 0
    assert stratified_rate_ci([1] * 50).ci[1] == 1.0


def test_strata_are_weighted_by_rows_not_reviews() -> None:
    labels = [1, 1, 0, 0] + [None] * 6 + [0, 0, 0, 1] + [None] * 86
    flag = [True] * 10 + [False] * 90
    result = stratified_rate_ci(labels, flag)
    assert result.estimate == pytest.approx(0.1 * 0.5 + 0.9 * 0.25)
    assert [(s.name, s.n, s.n_reviewed, s.n_positive) for s in result.strata] == [
        (True, 10, 4, 2),
        (False, 90, 4, 1),
    ]
    order = np.random.default_rng(0).permutation(100)
    shuffled = stratified_rate_ci(
        np.array(labels, dtype=object)[order], np.array(flag)[order]
    )
    assert shuffled.estimate == pytest.approx(result.estimate)
    assert shuffled.ci == pytest.approx(result.ci)
    assert "True: 2 of 4 reviews positive, 10 rows" in result.summary()


def test_difference_is_antisymmetric_and_needs_one_alpha() -> None:
    a = stratified_rate_ci([1] * 9 + [0] * 91)
    b = stratified_rate_ci([1] * 2 + [0] * 98)
    forward, back = rate_difference_ci(a, b), rate_difference_ci(b, a)
    assert forward.estimate == pytest.approx(0.07) == -back.estimate
    assert forward.ci == pytest.approx((-back.ci[1], -back.ci[0]))
    with pytest.raises(ValueError, match="same alpha"):
        rate_difference_ci(a, stratified_rate_ci([0, 1], alpha=0.1))


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"labels": [0.5, 1]}, "calibrated_mean_ci"),
        ({"labels": ["1", 0]}, "not text"),
        ({"labels": []}, "nonempty"),
        ({"labels": np.ma.masked_equal([0, 1], 1)}, "masked"),
        ({"labels": [None, None]}, "no reviewed rows"),
        ({"labels": [1, None], "strata": ["a", "b"]}, r"no reviewed rows.*'b'"),
        ({"labels": [1, 0], "strata": ["a", None]}, "missing values"),
        ({"labels": [1, 0], "strata": ["a", float("nan")]}, "missing values"),
        ({"labels": [1, 0], "strata": ["a"]}, "one value per label"),
        ({"labels": [1, 0], "alpha": 0}, "alpha"),
        ({"labels": [1, 0], "alpha": True}, "alpha"),
    ],
)
def test_bad_input_is_refused(kwargs: Dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stratified_rate_ci(**kwargs)


def _analyze(positives: int, propensities: Optional[np.ndarray] = None) -> Any:
    """400 rows, 100 labelled. With propensities, rows 0-79 are flagged: 40 of them
    are labelled (20 positive), and 60 of the 320 unflagged rows are."""
    rng = np.random.default_rng(3)
    labels: List[Optional[float]] = [None] * 400
    labels[:40] = [0.0] * 40
    labels[80:140] = [0.0] * 60
    if propensities is not None:
        labels[:20] = [1.0] * 20
    for row in range(80, 80 + positives):
        labels[row] = 1.0
    records = [
        {"prompt_id": f"p{i}", "judge_score": float(s), "oracle_label": labels[i]}
        for i, s in enumerate(rng.uniform(size=400))
    ]
    design: Dict[str, Any] = {}
    if propensities is not None:
        design = {
            "label_design": "known_propensity",
            "label_propensities": {"policy": propensities},
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return analyze_dataset(
            fresh_draws_data={"policy": records},
            fresh_judge_scale=(0, 1),
            fresh_oracle_scale=(0, 1),
            **design,
        )


FLAG_RATES = np.r_[np.full(80, 0.5), np.full(320, 60 / 320)]


@pytest.mark.parametrize("propensities", [None, FLAG_RATES], ids=["random", "flagged"])
@pytest.mark.parametrize("positives,warned", [(0, True), (4, True), (5, False)])
def test_calibrated_route_says_when_the_outcome_is_too_rare(
    caplog: pytest.LogCaptureFixture,
    propensities: Optional[np.ndarray],
    positives: int,
    warned: bool,
) -> None:
    """The 20 positives among flagged rows do not hide misses in the unflagged ones."""
    with caplog.at_level(logging.WARNING, logger="cje"):
        results = _analyze(positives, propensities)
    checked = 100 if propensities is None else 60
    expected = (positives, checked) if warned else None
    assert results.metadata["point_estimator"]["rare_outcome_counts"] == [expected]
    assert ("stratified_rate_ci" in caplog.text) is warned
    assert ("stratified_rate_ci" in results.summary()) is warned


@pytest.mark.parametrize("share_labelled", [0.2, 1.0])
def test_array_route_says_when_the_outcome_is_too_rare(
    caplog: pytest.LogCaptureFixture, share_labelled: float
) -> None:
    rng = np.random.default_rng(5)
    labels = np.full(500, np.nan)
    labels[: int(500 * share_labelled)] = 0.0
    labels[:2] = 1.0
    with caplog.at_level(logging.WARNING, logger="cje"):
        calibrated_mean_ci(rng.uniform(size=500), labels)
    assert caplog.text.count("stratified_rate_ci") == 1


def test_graded_outcomes_do_not_trigger_the_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rng = np.random.default_rng(6)
    scores = rng.uniform(size=300)
    labels = np.where(np.arange(300) < 60, 0.2 + 0.6 * scores, np.nan)
    with caplog.at_level(logging.WARNING, logger="cje"):
        calibrated_mean_ci(scores, labels)
    assert "stratified_rate_ci" not in caplog.text
