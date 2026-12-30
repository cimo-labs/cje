"""Labels that cannot support the usual interval: identical, mirrored or unidentified.

Each case used to look like a precise answer: 20 of 20 labels passing gave 100% with a
100% to 100% interval and `Status: good`, A/B pairs entered in both orders always gave
exactly 50%, and rows with blank ids were read as one prompt.
"""

import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from cje import analyze_dataset, compare_judges, stratified_rate_ci, transport_audit
from cje._ids import id_strings, is_blank_id
from cje.array_api import calibrated_mean_ci
from cje.data.models import EstimationResult, InferenceUnavailableError
from cje.data.validation import validate_direct_data
from cje.diagnostics import Status
from cje.diagnostics.robust_inference import (
    identical_outcome_limits,
    identical_outcomes,
    mirrored_pairs,
)

METHODS = ["cluster_robust", "bootstrap"]


def _rows(
    labels: np.ndarray, n: Optional[int] = None, seed: int = 0
) -> List[Dict[str, Any]]:
    """One row per prompt with random judge scores; the first rows are labelled."""
    n = len(labels) if n is None else n
    scores = np.random.default_rng(seed).uniform(size=n)
    rows: List[Dict[str, Any]] = [
        {"prompt_id": f"p{i}", "judge_score": float(scores[i])} for i in range(n)
    ]
    for row, label in zip(rows, labels):
        row["oracle_label"] = float(label)
    return rows


def _mirrored(
    n_pairs: int = 40,
    share_prompt: bool = True,
    n_labelled: Optional[int] = None,
    bias: float = 0.0,
) -> List[Dict[str, Any]]:
    """A/B pairs entered in both orders; raters prefer A 80% of the time."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n_pairs):
        score, label = float(rng.uniform()), float(rng.uniform() < 0.8)
        for j, (s, y) in enumerate(((score, label), (1 - score + bias, 1 - label))):
            row: Dict[str, Any] = {
                "prompt_id": f"p{i}" if share_prompt else f"p{i}-{j}"
            }
            row.update({"judge_score": s, "draw_idx": j if share_prompt else 0})
            if n_labelled is None or i < n_labelled:
                row["oracle_label"] = y
            rows.append(row)
    return rows


def _analyze(
    draws: Dict[str, List[Dict[str, Any]]],
    method: str = "cluster_robust",
    **kwargs: Any,
) -> EstimationResult:
    config: Dict[str, Any] = {"inference_method": method}
    if method == "bootstrap":
        config["n_bootstrap"] = 200
    return analyze_dataset(fresh_draws_data=draws, estimator_config=config, **kwargs)


def _status(result: EstimationResult, policy: str = "a") -> Status:
    assert result.diagnostics is not None
    statuses = result.diagnostics.status_per_policy
    assert statuses is not None
    return statuses[policy]


# --------------------------------------------------------------- identical labels


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [20, 100], ids=["all_labelled", "partly_labelled"])
@pytest.mark.parametrize("value", [0.0, 1.0])
def test_identical_labels_get_the_rate_interval_and_a_warning(
    method: str, n: int, value: float
) -> None:
    result = _analyze({"a": _rows(np.full(20, value), n)}, method)
    assert result.estimates[0] == pytest.approx(value)
    # The interval stratified_rate_ci gives for the same 20 reviews.
    expected = stratified_rate_ci(np.full(20, value)).ci
    assert result.ci()[0] == pytest.approx(expected)
    assert expected[1] - expected[0] > 0.1
    # Random scores may also fall outside the labelled range, which is worse.
    assert _status(result) != Status.GOOD
    text = result.summary()
    assert "a: every labelled outcome is the same (20 prompts checked)" in text
    assert "Status: good" not in text


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [20, 100], ids=["all_labelled", "partly_labelled"])
def test_array_function_agrees_and_follows_alpha(
    method: str, n: int, caplog: pytest.LogCaptureFixture
) -> None:
    scores = np.random.default_rng(0).uniform(size=n)
    labels = np.where(np.arange(n) < 20, 1.0, np.nan)
    with caplog.at_level(logging.WARNING, logger="cje"):
        result = calibrated_mean_ci(scores, labels, inference=method, alpha=0.1)
    assert result.ci == pytest.approx(stratified_rate_ci(np.ones(20), alpha=0.1).ci)
    assert "every labelled outcome is the same" in result.diagnostics["label_caveat"]
    assert "Caution: every labelled outcome is the same" in result.summary()
    assert "every labelled outcome is the same" in caplog.text


def test_wider_confidence_level_widens_the_identical_label_interval() -> None:
    result = _analyze({"a": _rows(np.ones(20))})
    assert result.ci(alpha=0.01)[0][0] < result.ci(alpha=0.05)[0][0]


def test_repeated_draws_of_one_prompt_do_not_add_evidence() -> None:
    rows = _rows(np.ones(10)) + [
        {**row, "draw_idx": 1, "judge_score": row["judge_score"] / 2}
        for row in _rows(np.ones(10))
    ]
    assert _analyze({"a": rows}).ci()[0] == pytest.approx(
        stratified_rate_ci(np.ones(10)).ci
    )


@pytest.mark.parametrize("method", METHODS)
def test_identical_labels_keep_their_scale(method: str) -> None:
    rows = _rows(np.full(20, 5.0))
    lower, upper = _analyze({"a": rows}, method, fresh_oracle_scale=(1, 5)).ci()[0]
    low = stratified_rate_ci(np.ones(20)).ci[0]
    assert (lower, upper) == pytest.approx((1 + 4 * low, 5.0))
    # Without a declared scale the range is unknown, so no interval is invented.
    undeclared = _analyze({"a": rows}, method)
    assert np.isnan(undeclared.ci()[0]).all()
    assert "pass fresh_oracle_scale=(lowest, highest)" in undeclared.summary()


def test_identical_label_interval_survives_saving() -> None:
    result = _analyze({"a": _rows(np.full(20, 5.0))}, fresh_oracle_scale=(1, 5))
    loaded = EstimationResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert loaded.ci()[0] == pytest.approx(result.ci()[0])
    assert loaded.summary() == result.summary()


@pytest.mark.parametrize("method", METHODS)
def test_calibration_borrowed_from_identical_labels_is_not_certain(method: str) -> None:
    result = _analyze({"a": _rows(np.ones(40)), "b": _rows(np.ones(0), 40)}, method)
    lower, upper = result.ci()[1]
    assert lower < 0.95 and upper == 1.0
    assert "b: every labelled outcome is the same" in result.summary()


@pytest.mark.parametrize("method", METHODS)
def test_two_perfect_policies_are_not_shown_to_be_equal(method: str) -> None:
    result = _analyze({"a": _rows(np.ones(20)), "b": _rows(np.ones(20))}, method)
    assert "a - b: unavailable" in result.summary()
    assert "[+0.000, +0.000]" not in result.summary()
    assert result.best_policy().decision_ready is False


@pytest.mark.parametrize("method", METHODS)
def test_identical_labels_do_not_decide_a_comparison(method: str) -> None:
    draws = {"a": _rows(np.ones(5)), "b": _rows(np.r_[np.zeros(40), np.ones(60)])}
    result = _analyze(draws, method)
    verdict = result.best_policy()
    assert (verdict.name, verdict.decision_ready) == ("a", False)
    assert "cje.rate_difference_ci" in verdict.decision_note
    text = result.summary()
    assert "[identical labels: a]" in text and "No decision-ready winner" in text


@pytest.mark.parametrize("method", METHODS)
def test_stored_interval_matches_the_reported_one(method: str) -> None:
    result = _analyze({"a": _rows(np.full(20, 5.0))}, method, fresh_oracle_scale=(1, 5))
    lower = result.ci()[0][0]
    assert lower < 5
    if method == "bootstrap":
        assert result.ci_info is not None and result.ci_info.lower is not None
        assert result.ci_info.lower[0] == lower
        assert result.metadata["bootstrap_ci"]["lower"][0] == lower


@pytest.mark.parametrize("method", METHODS)
def test_calibration_data_with_identical_labels_is_not_certain(method: str) -> None:
    calibration = [
        {**row, "prompt_id": f"c{i}"} for i, row in enumerate(_rows(np.ones(40)))
    ]
    draws = {"a": _rows(np.ones(0), 40, seed=1)}
    result = _analyze(draws, method, calibration_data=calibration)
    lower, upper = result.ci()[0]
    assert lower == pytest.approx(stratified_rate_ci(np.ones(40)).ci[0]) and upper == 1
    assert (
        "a: every labelled outcome is the same (40 prompts checked)" in result.summary()
    )


def test_a_label_scale_read_off_the_data_gives_no_interval() -> None:
    mixed = np.r_[np.full(10, 4.0), np.full(10, 5.0)]
    draws = {"a": _rows(np.full(20, 5.0)), "b": _rows(mixed)}
    assert np.isnan(_analyze(draws).ci()[0]).all()
    declared = _analyze(draws, fresh_oracle_scale=(1, 5))
    assert declared.ci()[0][0] == pytest.approx(
        1 + 4 * stratified_rate_ci(np.ones(20)).ci[0]
    )
    # output_scale is a display choice: it cannot stand in for the label scale.
    with pytest.raises(ValueError, match="Pass fresh_oracle_scale"):
        _analyze({"a": draws["a"]}, output_scale=(1, 5))


@pytest.mark.parametrize("rates", [(0.5, 0.01), (0.2, 0.02), (0.02, 0.2)])
def test_a_thinly_labelled_group_limits_what_identical_labels_show(rates: Any) -> None:
    group = np.repeat([0, 1], 1000)
    n_labelled = [int(1000 * rate) for rate in rates]
    rank = np.tile(np.arange(1000), 2)
    labelled = rank < np.array(n_labelled)[group]
    outcomes, rate = np.ones(int(labelled.sum())), np.array(rates)[group][labelled]
    record = identical_outcomes(outcomes, rate, np.flatnonzero(labelled))
    assert record is not None
    assert record["n_prompts"] == min(n_labelled)
    assert record["share"] == pytest.approx(0.5)
    thin = 1 - identical_outcome_limits(record, 0.05)[0]
    # A little less than the interval that also adds the well-labelled group's share.
    labels = np.where(labelled, 1.0, np.nan)
    exact = 1 - stratified_rate_ci(labels, group).ci[0]
    assert 0.85 * exact < thin <= exact
    pooled = 1 - stratified_rate_ci(outcomes).ci[0]
    assert thin > 2 * pooled


def test_too_few_of_the_rarer_outcome_is_not_good() -> None:
    result = _analyze({"a": _rows(np.r_[np.zeros(2), np.ones(98)])})
    assert _status(result) == Status.WARNING
    assert "2 labelled prompts with the rarer outcome" in result.summary()


def test_ordinary_labels_are_unchanged() -> None:
    labels = np.r_[np.zeros(30), np.ones(70)]
    result = _analyze({"a": _rows(labels)})
    assert _status(result) == Status.GOOD
    half = 1.984217 * np.std(labels, ddof=1) / 10
    assert result.ci()[0] == pytest.approx((0.7 - half, 0.7 + half), abs=1e-6)
    array = calibrated_mean_ci(np.linspace(0, 1, 100) ** 2, labels)
    assert array.diagnostics["label_caveat"] is None
    assert "Caution" not in array.summary()


def test_command_line_prints_the_caveat(
    tmp_path: Any, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cje.interface.cli import main

    lines = "".join(json.dumps(row) + "\n" for row in _rows(np.ones(20)))
    (tmp_path / "a_responses.jsonl").write_text(lines)
    monkeypatch.setattr("sys.argv", ["cje", "analyze", str(tmp_path)])
    assert main() == 0
    out = capsys.readouterr().out
    assert "95% CI [0.883, 1.000]" in out
    assert "  a: every labelled outcome is the same (20 prompts checked)" in out


# ---------------------------------------------------- pairs entered in both orders


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_labelled", [None, 25], ids=["all", "partly"])
def test_mirrored_pairs_get_no_interval(method: str, n_labelled: Optional[int]) -> None:
    draws = {
        "a": _mirrored(n_labelled=n_labelled),
        "b": _rows(np.r_[np.zeros(15), np.ones(25)]),
    }
    result = _analyze(draws, method)
    assert result.estimates[0] == pytest.approx(
        0.5, abs=0 if n_labelled is None else 0.05
    )
    assert np.isnan(result.ci()[0]).all()
    assert np.isfinite(result.ci()[1]).all()
    assert _status(result) != Status.GOOD
    assert "Entering each A/B pair in both orders does this" in result.summary()
    assert result.metadata["inference_unavailable_reasons"] == {"a": "mirrored_pairs"}
    with pytest.raises(InferenceUnavailableError, match="cancel out"):
        result.compare_policies("a", "b")


@pytest.mark.parametrize("method", METHODS)
def test_array_function_refuses_an_interval_for_mirrored_pairs(method: str) -> None:
    rows = _mirrored()
    result = calibrated_mean_ci(
        [row["judge_score"] for row in rows],
        [row["oracle_label"] for row in rows],
        cluster_ids=[row["prompt_id"] for row in rows],
        inference=method,
    )
    assert np.isnan(result.se) and np.isnan(result.ci).all()
    assert result.diagnostics["unavailable_reason"] == "mirrored_pairs"


def test_mirrored_rows_with_separate_ids_are_flagged_but_keep_their_interval() -> None:
    result = _analyze({"a": _mirrored(share_prompt=False)})
    assert np.isfinite(result.ci()[0]).all()
    assert _status(result) == Status.WARNING
    assert "every row has a mirror image" in result.summary()


def _check(rows: List[Dict[str, Any]]) -> Optional[str]:
    return mirrored_pairs(
        np.array([row["judge_score"] for row in rows]),
        np.array([row.get("oracle_label", np.nan) for row in rows]),
        np.array([row["prompt_id"] for row in rows]),
    )


def test_a_judge_with_position_bias_does_not_hide_mirrored_labels() -> None:
    assert _check(_mirrored(bias=0.1)) == "within_prompts"


@pytest.mark.parametrize("n_pairs", [2, 9])
def test_a_few_mirrored_pairs_are_enough_when_all_of_them_cancel(n_pairs: int) -> None:
    rows = _mirrored(n_pairs, bias=0.1)
    assert _check(rows) == "within_prompts"
    result = _analyze({"a": rows})
    assert np.isnan(result.ci()[0]).all() and _status(result) != Status.GOOD
    assert result.best_policy().decision_ready is False
    assert _check(_mirrored(1)) is None  # one prompt has no interval anyway


def test_a_label_slip_does_not_hide_mirrored_pairs() -> None:
    rows = _mirrored(100, bias=0.1)
    rows[0]["oracle_label"] = rows[1]["oracle_label"]
    assert _check(rows) == "within_prompts"
    for row in rows[:20:2]:
        row["oracle_label"] = 1.0
        rows[int(row["prompt_id"][1:]) * 2 + 1]["oracle_label"] = 1.0
    assert _check(rows) is None


def test_two_raters_with_agreeing_rows_dropped_are_not_mirrored() -> None:
    # 300 responses rated twice; where the raters agreed only one row is left, so
    # every repeated prompt holds one pass and one fail.
    prompts = np.r_[np.arange(300), np.arange(25)]
    labels = np.r_[np.ones(25), np.arange(275) % 4 > 0, np.zeros(25)]
    scores = np.random.default_rng(0).uniform(size=300)[prompts]
    assert mirrored_pairs(scores, labels, prompts) is None


def test_ordinary_repeated_draws_are_not_mirrored() -> None:
    rng = np.random.default_rng(2)
    prompts = np.repeat(np.arange(60), 2)
    scores, labels = rng.uniform(size=120), (rng.uniform(size=120) < 0.5) * 1.0
    assert mirrored_pairs(scores, labels, prompts) is None
    # Every repeated prompt passes twice; single-draw prompts vary.
    single = np.r_[prompts, np.arange(100, 130)]
    labels = np.r_[np.ones(120), rng.uniform(size=30) < 0.5]
    assert mirrored_pairs(rng.uniform(size=150), labels, single) is None
    assert mirrored_pairs(scores, np.full(120, np.nan), prompts) is None


def test_coarse_judge_scores_do_not_match_by_chance() -> None:
    scores = np.tile(np.arange(1, 6) / 5, 5)
    assert mirrored_pairs(scores, scores, np.arange(25)) is None


# ------------------------------------------------------------------- blank ids


class NAType:
    """Stands in for pandas.NA, which is matched by type name: pandas is optional."""

    def __repr__(self) -> str:
        return "<NA>"


@pytest.mark.parametrize(
    "blank", [None, float("nan"), np.float64("nan"), "", "  ", "nan", NAType()]
)
def test_blank_ids_are_refused_everywhere(blank: Any) -> None:
    rng = np.random.default_rng(3)
    scores, labels = rng.uniform(size=60), (rng.uniform(size=60) < 0.6) * 1.0
    ids = [blank if i < 10 else f"p{i}" for i in range(60)]
    fitted = calibrated_mean_ci(scores, np.where(np.arange(60) < 40, labels, np.nan))
    message = "10 of 60 rows are blank"
    with pytest.raises(ValueError, match=message):
        calibrated_mean_ci(scores, labels, cluster_ids=ids)
    with pytest.raises(ValueError, match=message):
        compare_judges({"x": scores, "y": 1 - scores}, labels, cluster_ids=ids)
    with pytest.raises(ValueError, match=message):
        transport_audit(
            scores, labels, fitted.calibrator, delta_max=0.1, cluster_ids=ids
        )
    rows = [
        {"prompt_id": i, "judge_score": float(s), "oracle_label": float(y)}
        for i, s, y in zip(ids, scores, labels)
    ]
    with pytest.raises(ValueError, match="missing required field 'prompt_id'"):
        analyze_dataset(fresh_draws_data={"a": rows})
    valid, issues = validate_direct_data([{**r, "target_policy": "a"} for r in rows])
    assert not valid and any("10/60 records" in issue for issue in issues)


def test_real_pandas_missing_values_are_blank() -> None:
    pd = pytest.importorskip("pandas")
    ids = pd.Series(["p1", None, "p3"], dtype="string")
    assert [is_blank_id(value) for value in (pd.NA, pd.NaT, *ids)] == [
        True,
        True,
        False,
        True,
        False,
    ]


def test_a_blank_id_falls_back_to_the_prompt_text() -> None:
    rows = _rows(np.r_[np.zeros(10), np.ones(20)])
    for i, row in enumerate(rows):
        row.update({"prompt_id": float("nan"), "prompt": f"question {i}"})
    assert _analyze({"a": rows}).metadata["n_clusters"] == {"a": 30}


@pytest.mark.parametrize("value", [0, "0", 0.0, "a", "N/A", np.int64(3), False])
def test_real_ids_are_not_blank(value: Any) -> None:
    assert not is_blank_id(value)
    assert id_strings([value]) == [str(value)]


def test_blanks_that_numpy_turned_into_text_are_refused() -> None:
    with pytest.raises(ValueError, match="1 of 2 rows are blank"):
        id_strings(np.array(["p1", np.nan]))
