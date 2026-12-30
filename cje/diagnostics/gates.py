"""Canonical diagnostic gate thresholds and status helpers.

Single source of truth for the CJE paper's diagnostic gates
(arXiv:2512.11150). Every surface that grades diagnostics must import
thresholds from this module so that a given number receives the same
verdict everywhere.

Diagnostic summary:

- Scalar range support: >= 5% of target judge-score mass outside the labeled
  calibration range triggers REFUSE-LEVEL for absolute claims. This check does
  not establish residual transport or the validity of policy rankings.
- Scope of calibration-map gates: a REFUSE-LEVEL badge or a residual-transport
  FAIL gates a policy only when its reported level depends on the calibration
  map (``level_gate_scope``). Complete-oracle means never do; residual-
  corrected estimates do not when their correction design check passes
  (``correction_design_check``).
"""

import contextlib
import contextvars
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np

from .models import Status

# ---------------------------------------------------------------------------
# Coverage badge (boundary_card)
# ---------------------------------------------------------------------------
# Fraction of target judge-score mass outside the oracle calibration range
# at or above which level claims are refused (REFUSE-LEVEL).
OUT_OF_RANGE_REFUSE_THRESHOLD = 0.05

# Fraction of calibrated rewards near the oracle reward bounds at or above
# which the card downgrades to CAUTION (boundary effects likely) when the
# out-of-range mass is below the refuse threshold.
SATURATION_CAUTION_THRESHOLD = 0.20

# Canonical boundary-card status -> per-policy Status ladder: a CAUTION card
# is a real WARNING tier between GOOD and CRITICAL (it used to leave the
# policy GOOD, making CAUTION invisible in overall_status).
BOUNDARY_CARD_STATUS_TO_STATUS: Dict[str, Status] = {
    "OK": Status.GOOD,
    "CAUTION": Status.WARNING,
    "REFUSE-LEVEL": Status.CRITICAL,
    "INCONCLUSIVE": Status.WARNING,
}

# ---------------------------------------------------------------------------
# Transport audit (audit_transportability)
# ---------------------------------------------------------------------------
# Deprecated compatibility constant. Residual audits are graded against an
# explicit, user-declared delta_max; this value is not used by the classifier.
TRANSPORT_FAIL_DELTA_THRESHOLD = 0.05

# Canonical transport status -> Status ladder for consumers that grade
# TransportDiagnostics alongside other diagnostics.
TRANSPORT_STATUS_TO_STATUS: Dict[str, Status] = {
    "PASS": Status.GOOD,
    "FAIL": Status.CRITICAL,
    "INCONCLUSIVE": Status.WARNING,
    "NOT_GRADED": Status.WARNING,
    # NOT_CHECKED means no probe was supplied at all — informational, not a
    # defect: it maps to GOOD so probe-less runs do not warn in worst-status
    # rollups. The per-policy audit record still says NOT_CHECKED explicitly.
    "NOT_CHECKED": Status.GOOD,
    # Compatibility for previously serialized diagnostics only.
    "WARN": Status.WARNING,
}


_STATUS_ORDER = {Status.GOOD: 0, Status.WARNING: 1, Status.CRITICAL: 2}


def worst_status(*statuses: Optional[Status]) -> Status:
    """Combine statuses, returning the worst. None entries are ignored.

    Returns Status.GOOD when no non-None status is provided.
    """
    worst = Status.GOOD
    for status in statuses:
        if status is not None and _STATUS_ORDER[status] > _STATUS_ORDER[worst]:
            worst = status
    return worst


# ---------------------------------------------------------------------------
# Which estimates the calibration-map gates apply to
# ---------------------------------------------------------------------------
# A transport FAIL and a REFUSE-LEVEL badge are statements about the
# calibration map. They gate a policy's level only when that level depends on
# the map. A complete-oracle mean ("direct_oracle") never does. A residual-
# corrected estimate ("augmented") does not either, provided its labelled rows
# really are the declared design's sample of the evaluation rows; then the
# exemption swaps the hard gate for the corrected interval, so it needs enough
# labels for that interval to be trusted. Where the constants come from (all
# simulations):
#
# * Floor: with one labelled row per prompt, a nominal 95% interval covered
#   90-93% at 10 labelled prompts and 93-94% at 20. The floor counts effective
#   prompts (Kish count of the inverse-propensity weights over prompts), which
#   is smaller when a few prompts carry most of the labels or the weight.
# * Known propensities also need a design effective sample size
#   N^2 / sum(1 / p) of at least the floor. With a 10% stratum labelled at
#   p=0.005 and the rest at 0.08, a median of 29 prompts was labelled, the
#   design effective n was 13 and the interval covered 17% of the time.
# * Balance threshold: under labels drawn as declared, max |t| reached 3 in
#   0-0.5% of runs (representative) and 0.1-2.0% (known propensities), across
#   judge types, draws per prompt and label counts. Labels taken from the top,
#   the bottom or a band of the scores were caught in every run at 20 or more
#   labelled prompts; a mild tilt towards high scores in only 6-75%.
# * Rows beyond the labelled scores: when raters skip the lowest-scored
#   responses, the labelled rows can pass the balance check while the interval
#   covers as little as 27% of the time. The correction then says nothing about
#   the skipped rows, so a REFUSE-LEVEL or FAIL stays unless fewer than
#   OUT_OF_RANGE_REFUSE_THRESHOLD of the policy's rows lie there.
CORRECTION_EXEMPT_MIN_LABELLED_PROMPTS = 20
CORRECTION_DESIGN_BALANCE_T = 3.0


def level_gate_scope(
    route: Optional[str], check: Optional[Mapping[str, Any]], finding: str
) -> Tuple[bool, Optional[str]]:
    """Whether a calibration-map finding applies to a policy's reported level.

    ``finding`` is a boundary-card status or a transport status. Returns
    ``(applies, exemption)``. A complete-oracle mean (``"direct_oracle"``) never
    depends on the map, as before. An ``"augmented"`` (residual-corrected) level
    does not either when its correction design check passed:
    ``(False, "residual_corrected")``. A ``"REFUSE-LEVEL"`` or ``"FAIL"`` also
    needs the policy's own labels to reach its scores: it stays when
    ``OUT_OF_RANGE_REFUSE_THRESHOLD`` or more of the rows lie beyond every
    labelled one, where the correction has seen nothing. Every other policy keeps
    the map's gates in full: ``(True, None)``.
    """
    if route == "direct_oracle":
        return False, "direct_oracle"
    if route != "augmented" or check is None or check.get("passed") is not True:
        return True, None
    if finding in ("REFUSE-LEVEL", "FAIL") and _beyond_labels(check):
        return True, None
    return False, "residual_corrected"


def _beyond_labels(check: Mapping[str, Any]) -> bool:
    """Whether too many rows score outside the policy's own labelled rows."""
    outside = check.get("outside_label_range")
    return outside is None or float(outside) >= OUT_OF_RANGE_REFUSE_THRESHOLD


def correction_design_check(
    judge_scores: Any,
    observed: Any,
    cluster_ids: Any,
    label_design: str,
    propensities: Optional[Any] = None,
    labelled_outcomes_constant: bool = False,
) -> Dict[str, Any]:
    """Check that a residual correction's labels can lift map gates.

    Inputs are one policy's evaluation rows. The check requires at least
    ``CORRECTION_EXEMPT_MIN_LABELLED_PROMPTS`` effective labelled prompts
    (Kish count over prompt clusters of the inverse-propensity weights), a
    known-propensity design effective sample size ``N^2 / sum(1/p)`` of at
    least the same floor, no unlabelled row declared certain to be labelled
    (known propensity 1), non-constant labelled outcomes, and judge-score
    balance: the Horvitz-Thompson weighted labelled rows must reproduce the
    mean and spread of the judge score over all rows (and, under known
    propensities, the row count) within ``CORRECTION_DESIGN_BALANCE_T``
    design standard errors. The standard errors are prompt-cluster ones, so
    labels drawn by prompt (every draw of a sampled prompt) are graded
    correctly, floored by the variance the declared design implies for the
    judge score, which is known on every row: the row-level Poisson variance
    (at the declared propensities, or for representative labels at the
    labelled-row fraction) and, for representative labels, the variance of
    sampling whole prompts at the labelled-prompt fraction. The floor keeps a
    rare score value that no labelled row happens to have (a pass/fail judge
    with few failures) from failing random labels.

    It is a falsification check, not proof: it can catch labels strongly
    selected by judge score, but not a mild tilt or selection unrelated to the
    score, and it does not balance calibrator covariates.

    Returns a JSON-safe dict with ``design``, ``labelled_prompts``,
    ``effective_labelled_prompts``, ``design_effective_n``,
    ``expected_labelled_rows`` and ``unlabelled_certain_rows`` (None unless
    known-propensity), ``outside_label_range`` (share of rows scored below or
    above every labelled row; not part of ``passed``, see `level_gate_scope`),
    ``balance_t`` ({variable: t}; t is None when a deviation has no design
    variance, which fails balance), ``passed`` and ``failed`` (failure codes,
    in order).
    """
    if label_design not in ("representative", "known_propensity"):
        raise ValueError(
            "correction_design_check needs label_design 'representative' or "
            f"'known_propensity', got {label_design!r}"
        )
    scores = np.asarray(judge_scores, dtype=float).reshape(-1)
    mask = np.asarray(observed, dtype=bool).reshape(-1)
    n_rows = len(scores)
    clusters = np.asarray(cluster_ids)
    if mask.shape != (n_rows,) or clusters.shape[:1] != (n_rows,):
        raise ValueError("judge_scores, observed and cluster_ids must be row-aligned")
    if n_rows == 0:
        raise ValueError("correction_design_check needs at least one row")
    if not np.all(np.isfinite(scores)):
        raise ValueError("judge_scores must be finite")
    unique_clusters, cluster_index = np.unique(clusters, return_inverse=True)
    cluster_index = np.asarray(cluster_index).reshape(-1)
    n_labelled = int(np.sum(mask))

    known = label_design == "known_propensity"
    if known:
        if propensities is None:
            raise ValueError("known_propensity design check needs propensities")
        inclusion = np.asarray(propensities, dtype=float).reshape(-1)
        if inclusion.shape != (n_rows,):
            raise ValueError("propensities must align to the policy's rows")
        if not np.all(np.isfinite(inclusion)) or np.any(
            (inclusion <= 0) | (inclusion > 1)
        ):
            raise ValueError("propensities must be finite in (0, 1]")
    else:
        inclusion = np.full(n_rows, n_labelled / n_rows, dtype=float)

    weights = np.zeros(n_rows, dtype=float)
    weights[mask] = 1.0 / inclusion[mask]
    labelled_clusters = np.unique(cluster_index[mask])
    prompt_fraction = len(labelled_clusters) / len(unique_clusters)
    if n_labelled:
        cluster_weights = np.bincount(cluster_index, weights=weights)[labelled_clusters]
        # Scaled by the largest weight so tiny propensities cannot overflow.
        cluster_weights = cluster_weights / np.max(cluster_weights)
        effective = float(np.sum(cluster_weights) ** 2 / np.sum(cluster_weights**2))
    else:
        effective = 0.0
    # Round away float noise so the floor is inclusive (20 equal clusters
    # must give exactly 20, not 19.999999999999996).
    effective = round(effective, 9)
    design_effective_n = (
        round(float(n_rows**2 / np.sum(1.0 / inclusion)), 9) if known else None
    )

    # Under known propensities a row declared certain (p = 1) is always
    # labelled; an unlabelled one contradicts the declared design ("1 = no
    # reweighting" is the usual slip), and the Horvitz-Thompson correction
    # then leaves the level close to the map's.
    certain_unlabelled = int(np.sum((inclusion >= 1.0) & ~mask)) if known else None

    outside = 1.0
    if n_labelled:
        low, high = np.min(scores[mask]), np.max(scores[mask])
        outside = float(np.mean((scores < low) | (scores > high)))

    spread_raw = np.abs(scores - np.median(scores))
    balance_variables: Dict[str, np.ndarray] = {}
    if known:
        balance_variables["label_count"] = np.ones(n_rows, dtype=float)
    balance_variables["judge_level"] = scores - np.mean(scores)
    balance_variables["judge_spread"] = spread_raw - np.mean(spread_raw)
    # Centred deviations at float-noise size (a constant score, or a spread
    # that is identical on every row) are exactly zero. The scale includes the
    # score magnitude so a constant score (zero range) is covered too.
    noise = 1e-9 * max(
        float(np.max(scores) - np.min(scores)), float(np.max(np.abs(scores)))
    )
    balance_t: Dict[str, Optional[float]] = {}
    degenerate = False
    for name, values in balance_variables.items():
        x = values
        if name != "label_count":
            x = np.where(np.abs(values) <= noise, 0.0, values)
        deviation = (weights - 1.0) * x
        numerator = float(np.sum(deviation))
        # Prompt-cluster variance over all clusters, for both designs. Labels
        # are often drawn by prompt (every draw of a sampled prompt), and a
        # row-level variance then understates the variance by about the draws
        # per prompt. The cluster estimate uses only the realised labels, so
        # it can be near zero when a score value is rare and no labelled row
        # has it (a pass/fail judge with 3% failures). The judge score is
        # known on every row, so the variance the declared design implies is
        # computed from all rows and used as a floor: the row-level Poisson variance
        # at the declared (known) or realised (representative) row
        # propensity, and for representative labels also the variance from
        # sampling whole prompts at the realised labelled-prompt fraction.
        # An overflow is handled below as an unusable variance.
        with np.errstate(over="ignore", invalid="ignore"):
            variance = float(np.sum(np.bincount(cluster_index, weights=deviation) ** 2))
            if known or n_labelled:
                poisson = float(np.sum((1.0 - inclusion) / inclusion * x**2))
                variance = max(variance, poisson)
            if not known and n_labelled:
                variance = max(
                    variance,
                    (1.0 - prompt_fraction)
                    / prompt_fraction
                    * float(np.sum(np.bincount(cluster_index, weights=x) ** 2)),
                )
        tolerance = 1e-9 * max(1.0, float(np.sum(np.abs(deviation))))
        if variance > 0 and np.isfinite(variance) and np.isfinite(numerator):
            balance_t[name] = float(numerator / np.sqrt(variance))
        elif np.isfinite(numerator) and abs(numerator) <= tolerance:
            balance_t[name] = 0.0
        else:
            # A deviation with no usable design variance: unbalanced, with an
            # undefined t (None keeps the record JSON-safe).
            balance_t[name] = None
            degenerate = True

    failed: List[str] = []
    if effective < CORRECTION_EXEMPT_MIN_LABELLED_PROMPTS:
        failed.append("too_few_effective_labelled_prompts")
    if (
        design_effective_n is not None
        and design_effective_n < CORRECTION_EXEMPT_MIN_LABELLED_PROMPTS
    ):
        failed.append("low_design_effective_n")
    if certain_unlabelled:
        failed.append("unlabelled_rows_declared_certain")
    if labelled_outcomes_constant:
        failed.append("labelled_outcomes_constant")
    if (
        degenerate
        or max(abs(t) for t in balance_t.values() if t is not None)
        >= CORRECTION_DESIGN_BALANCE_T
    ):
        failed.append("labelled_rows_unbalanced")
    return {
        "design": str(label_design),
        "labelled_prompts": int(len(labelled_clusters)),
        "effective_labelled_prompts": float(effective),
        "design_effective_n": design_effective_n,
        "expected_labelled_rows": float(np.sum(inclusion)) if known else None,
        "unlabelled_certain_rows": certain_unlabelled,
        "outside_label_range": outside,
        "balance_t": balance_t,
        "passed": not failed,
        "failed": failed,
    }


def _design_words(check: Optional[Mapping[str, Any]]) -> str:
    design = check.get("design") if check is not None else None
    return "known-propensity" if design == "known_propensity" else "representative"


def _balance_text(check: Mapping[str, Any]) -> str:
    return ", ".join(
        (
            f"{name} t={float(value):+.2f}"
            if value is not None
            else f"{name} t undefined (no design variance)"
        )
        for name, value in (check.get("balance_t") or {}).items()
    )


def _certain_text(check: Mapping[str, Any]) -> str:
    count = int(check.get("unlabelled_certain_rows") or 0)
    return (
        f"{count} unlabelled row{'s have' if count != 1 else ' has'} a declared "
        "label propensity of 1 (certain to be labelled)"
    )


def _rare_rows_dominate(check: Mapping[str, Any]) -> bool:
    """Whether a low design effective n comes from uneven propensities.

    At equal propensities it is just the expected number of labels, and too few
    labels is no contradiction. Uneven ones push it below that count.
    """
    return "low_design_effective_n" in (check.get("failed") or []) and float(
        check.get("design_effective_n") or 0.0
    ) < 0.8 * float(check.get("expected_labelled_rows") or 0.0)


def correction_remedy(check: Mapping[str, Any]) -> str:
    """What would let a policy's own labels lift a calibration-map gate."""
    failed = list(check.get("failed") or [])
    if "unlabelled_rows_declared_certain" in failed:
        return "declare the probability with which each row was sent for labelling"
    if "labelled_rows_unbalanced" in failed:
        return (
            f"its labelled rows do not look like a {_design_words(check)} sample, "
            "so label a fresh random sample"
        )
    if "labelled_outcomes_constant" in failed:
        return "every labelled outcome is the same, so label more random rows"
    if failed:
        return (
            f"label at least {CORRECTION_EXEMPT_MIN_LABELLED_PROMPTS} random "
            "prompts, spread evenly"
        )
    return (
        f"{float(check.get('outside_label_range') or 0.0):.0%} of its judge scores "
        "lie beyond every labelled one, so label more random rows"
    )


def corrected_gate_note(finding: str, check: Optional[Mapping[str, Any]]) -> str:
    """Why a map finding does not gate a residual-corrected policy."""
    effective = float((check or {}).get("effective_labelled_prompts", 0.0))
    return (
        f"{finding} describes the calibration map, not this estimate: the "
        f"estimate is residual-corrected with {effective:.0f} effective "
        f"labelled prompts ({_design_words(check)} design; labelled rows passed "
        "the design balance check and reach its judge scores), so it does not gate "
        "this policy"
    )


def correction_caution(
    policy: Optional[str], check: Optional[Mapping[str, Any]]
) -> Optional[str]:
    """WARNING text for a failed correction design check, or None.

    Warns only on failures the reported interval does not already show:
    labelled rows that do not match the declared design
    (``labelled_rows_unbalanced``), a small known-propensity design effective
    sample size caused by rare, heavily weighted rows (``low_design_effective_n``),
    and unlabelled rows declared at propensity 1
    (``unlabelled_rows_declared_certain``). Few labelled prompts usually shows as a
    wide interval, and constant labelled outcomes already warn.

    ``policy`` names the estimator's policy, whose calibration-map gates still
    apply. ``None`` gives the wording for ``calibrated_mean_ci``, which has a
    single estimate and no policies or reliability gates; there the coverage
    badge is what still applies.
    """
    if check is None:
        return None
    failed = list(check.get("failed") or [])
    its = "its" if policy is not None else "the"
    sentences: List[str] = []
    if "unlabelled_rows_declared_certain" in failed:
        sentences.append(
            _certain_text(check)
            + ", which the declared design rules out: propensity 1 means a row "
            "is always labelled, not 'no reweighting'. The Horvitz-Thompson "
            "correction counts those rows as having zero residual, which pulls "
            "the level toward the calibration map's. Declare the probability "
            "with which each row was sent for labelling."
        )
    if "labelled_rows_unbalanced" in failed:
        design = _design_words(check)
        text = (
            f"{its} labelled rows do not look like a {design} sample of {its} "
            f"evaluation rows ({_balance_text(check)}). The corrected estimate "
            "assumes they are; labels chosen by score, availability or "
            "difficulty can bias it in either direction."
        )
        sentences.append(text if not sentences else "Also, " + text)
    if _rare_rows_dominate(check):
        text = (
            "the declared label propensities give a design effective sample "
            f"size of {float(check.get('design_effective_n') or 0.0):.1f} "
            f"(< {CORRECTION_EXEMPT_MIN_LABELLED_PROMPTS}); a few rare "
            "high-weight rows dominate the Horvitz-Thompson correction and its "
            "interval can under-cover badly."
        )
        sentences.append(text if not sentences else "Also, " + text)
    if not sentences:
        return None
    if policy is None:
        return (
            "Residual correction: "
            + " ".join(sentences)
            + " The coverage badge still applies to this estimate."
        )
    return (
        f"Residual correction for policy {policy!r}: "
        + " ".join(sentences)
        + " Calibration-map gates still apply to this policy."
    )


def correction_check_line(check: Optional[Mapping[str, Any]]) -> Optional[str]:
    """One short ``summary()`` clause for what ``correction_caution`` warns about."""
    failed = list((check or {}).get("failed") or [])
    parts: List[str] = []
    if check is not None and "unlabelled_rows_declared_certain" in failed:
        parts.append(_certain_text(check))
    if check is not None and "labelled_rows_unbalanced" in failed:
        parts.append(
            f"its labelled rows do not look like a {_design_words(check)} sample "
            "of its rows"
        )
    if check is not None and _rare_rows_dominate(check):
        parts.append(
            "its declared label propensities give a design effective sample size "
            f"of {float(check.get('design_effective_n') or 0.0):.1f} "
            f"(< {CORRECTION_EXEMPT_MIN_LABELLED_PROMPTS})"
        )
    if not parts:
        return None
    return "; ".join(parts) + ", so the estimate can be off by more than its CI says"


# Planning re-runs the estimator on many subsamples only to measure standard
# errors, so a per-replicate caution would only repeat (fit_variance_model
# checks the pilot's label balance once itself). Context-local, so other
# threads and callers still warn.
_CORRECTION_CAUTION_QUIET: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "cje_correction_caution_quiet", default=False
)


@contextlib.contextmanager
def _quiet_correction_caution() -> Iterator[None]:
    """Do not log ``correction_caution`` WARNINGs inside this block."""
    token = _CORRECTION_CAUTION_QUIET.set(True)
    try:
        yield
    finally:
        _CORRECTION_CAUTION_QUIET.reset(token)


def _correction_caution_quiet() -> bool:
    return _CORRECTION_CAUTION_QUIET.get()


def residual_corrected_suffix(record: Optional[Mapping[str, Any]]) -> str:
    """Display suffix for an audit or card whose finding was not applied.

    Non-empty only for a record with ``gate_exemption`` ``"residual_corrected"``
    (an augmented policy whose correction design check passed).
    """
    if record and record.get("gate_exemption") == "residual_corrected":
        return " (calibration map only; estimate residual-corrected)"
    return ""
