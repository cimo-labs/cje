"""Direct Method estimator for on-policy evaluation with fresh draws.

This estimator is for scenarios where you have:
- Fresh draws from multiple policies on the same prompts
- Judge scores for all outputs
- Oracle labels on a slice (for calibration)
- NO importance weights (no teacher-forced logprobs)

It computes the calibrated plug-in: V̂(πⱼ) = E[f̂(S)] for each policy.

Key differences from IPS/DR:
- No causal inference (not estimating counterfactual deployment)
- Direct comparison on evaluation set
- Simpler data requirements
- Paired comparisons when prompts match

Use this when you want: "Which policy is best on this eval set?"
Don't use for: "What would happen if we deployed π' in production?"
"""

from typing import Dict, List, Optional, Any, Tuple, cast
import numpy as np
import logging
import warnings
from dataclasses import dataclass
from numbers import Integral

from ..data.models import CIInfo, EstimationResult
from ..diagnostics.models import DirectDiagnostics, Status
from ..diagnostics.gates import (
    BOUNDARY_CARD_STATUS_TO_STATUS,
    _correction_caution_quiet,
    correction_caution,
    correction_design_check,
    corrected_gate_note,
    level_gate_scope,
    worst_status,
)
from ..diagnostics.robust_inference import (
    CalibrationProvenance,
    DirectEvalTable,
    DirectPointEstimate,
    LabelDesign,
    build_direct_eval_table,
    combine_cluster_and_oracle,
    compute_direct_point_estimate,
    correction_fitted_parameters,
    direct_oracle_jackknife_estimates,
    identical_outcomes,
    label_caveats,
    labelled_cluster_crv1,
    labelled_cluster_df,
    labelled_cluster_variance,
    mirrored_pairs,
    oracle_jackknife_variance,
    residual_predictions_for_evaluation,
    validate_calibration_provenance,
)

logger = logging.getLogger(__name__)


class _DefaultInt(int):
    """Typed marker for an omitted integer option in the public signature."""


_DEFAULT_N_BOOTSTRAP = _DefaultInt(2000)
_DEFAULT_BOOTSTRAP_SEED = _DefaultInt(42)


@dataclass
class PolicyData:
    """Data for a single policy in direct mode."""

    policy: str
    judge_scores: np.ndarray
    calibrated_rewards: np.ndarray
    prompt_ids: List[str]


class CalibratedDirectEstimator:
    """Calibrated direct method for on-policy evaluation.

    Estimates V(πⱼ) = E_πⱼ[f*(S)] by averaging calibrated rewards over
    fresh draws from each policy.

    This is NOT off-policy evaluation - it evaluates each policy on the
    prompts you provided, without accounting for production context distribution
    or using importance weights.

    Supported inference methods are:
    - "bootstrap"
    - "cluster_robust"
    - "auto"

    Args:
        target_policies: List of policy names to evaluate
        reward_calibrator: Optional calibrator to map judge scores to rewards.
            If None, uses raw judge scores (uncalibrated "naive" mode).
        paired_comparison: If True, use within-prompt differences when possible
        oua_jackknife: Whether to include calibration uncertainty via the oracle jackknife
        inference_method: How to compute standard errors. One of:
            - "cluster_robust": Cluster-robust SEs plus the calibration-aware
              oracle jackknife (default). A policy corrected by
              representative labels takes ``n_L - q`` degrees of freedom
              from its ``n_L`` labelled prompt clusters (``q`` = 1, or 2 for
              the tuned slope) and scales their share of the sampling
              variance by ``n_L / (n_L - q)``
            - "bootstrap": Cluster bootstrap with calibrator refit
            - "auto": Choose based on data characteristics
            The bootstrap remains available when refit-based percentile intervals
            are desired. For backward compatibility, supplying a bootstrap-only
            option while omitting this argument also selects bootstrap with a warning.
        n_bootstrap: Number of bootstrap replicates (default 2000 when
            bootstrap is selected). Supplying this without ``inference_method``
            selects bootstrap for backward compatibility and emits a warning.
        bootstrap_seed: Random seed for bootstrap reproducibility (default 42).
            Supplying this without ``inference_method`` has the same backward-
            compatibility behavior as ``n_bootstrap``.
        use_augmented_estimator: If True, use AIPW-style residual augmentation
        correction_weight: Weight on the calibrated prediction inside the
            residual correction: ``"one"`` (default; the plain augmented
            estimator, the 0.8.x behaviour) or ``"tuned"`` (opt-in; the
            power-tuned PPI++ weight, the least-squares slope of the labelled
            outcomes on the predictions clipped to [0, 1]).  The tuned weight
            applies to representative label designs only; it falls back to one
            below 20 labelled prompts per policy, when fewer than 5 labelled
            prompts differ from the most common outcome, or when the
            predictions are constant.  Its gain over weight one is asymptotic:
            at 20 to 60 labels per policy it was within about half a percent of
            weight one in realised error on held-out benchmarks, ahead mainly
            where weight one over-corrects.  ``metadata["point_estimator"]``
            reports the weight and the reason per policy.

    Example:
        >>> # Fresh draws from multiple policies
        >>> estimator = CalibratedDirectEstimator(
        ...     target_policies=["policy_a", "policy_b"],
        ...     reward_calibrator=calibrator  # Optional
        ... )
        >>> estimator.add_fresh_draws("policy_a", fresh_draws_a)
        >>> estimator.add_fresh_draws("policy_b", fresh_draws_b)
        >>> result = estimator.fit_and_estimate()
    """

    _VALID_INFERENCE_METHODS = {"bootstrap", "cluster_robust", "auto"}

    def __init__(
        self,
        target_policies: List[str],
        reward_calibrator: Optional[Any] = None,
        paired_comparison: bool = True,
        oua_jackknife: bool = True,
        inference_method: Optional[str] = None,
        n_bootstrap: int = _DEFAULT_N_BOOTSTRAP,
        bootstrap_seed: int = _DEFAULT_BOOTSTRAP_SEED,
        use_augmented_estimator: bool = True,
        calibration_provenance: Optional[CalibrationProvenance] = None,
        label_design: Optional[LabelDesign] = None,
        correction_weight: str = "one",
    ):
        self.target_policies = list(target_policies)
        self.reward_calibrator = reward_calibrator
        if correction_weight not in ("one", "tuned"):
            raise ValueError(
                f"correction_weight must be 'one' or 'tuned', got {correction_weight!r}"
            )
        self.correction_weight = correction_weight
        self.oua_jackknife = oua_jackknife
        self.paired_comparison = paired_comparison
        self._fitted = False
        self._results: Optional[EstimationResult] = None
        bootstrap_options_explicit = not isinstance(
            n_bootstrap, _DefaultInt
        ) or not isinstance(bootstrap_seed, _DefaultInt)
        self._inference_method_explicit = (
            inference_method is not None or bootstrap_options_explicit
        )

        if inference_method is None and bootstrap_options_explicit:
            warnings.warn(
                "n_bootstrap/bootstrap_seed were supplied without "
                "inference_method; selecting inference_method='bootstrap' "
                "for backward compatibility. Set inference_method explicitly "
                "to silence this warning.",
                UserWarning,
                stacklevel=2,
            )
            inference_method = "bootstrap"

        normalized_inference = (
            inference_method.strip().lower()
            if inference_method is not None
            else "cluster_robust"
        )
        if normalized_inference not in self._VALID_INFERENCE_METHODS:
            allowed = ", ".join(sorted(self._VALID_INFERENCE_METHODS))
            raise ValueError(
                f"Invalid inference_method '{inference_method}'. "
                f"Expected one of: {allowed}. "
                "If you want oracle jackknife augmentation, set "
                "oua_jackknife=True with a valid inference_method."
            )
        if normalized_inference == "cluster_robust" and bootstrap_options_explicit:
            warnings.warn(
                "n_bootstrap/bootstrap_seed do not apply to "
                "inference_method='cluster_robust' and will be ignored.",
                UserWarning,
                stacklevel=2,
            )
            resolved_n_bootstrap = 2000
            resolved_bootstrap_seed = 42
        else:
            resolved_n_bootstrap = (
                2000 if isinstance(n_bootstrap, _DefaultInt) else n_bootstrap
            )
            if not isinstance(resolved_n_bootstrap, Integral) or isinstance(
                resolved_n_bootstrap, bool
            ):
                raise TypeError("n_bootstrap must be an integer")
            resolved_n_bootstrap = int(resolved_n_bootstrap)
            if resolved_n_bootstrap < 2:
                raise ValueError("n_bootstrap must be at least 2")
            resolved_bootstrap_seed = (
                42 if isinstance(bootstrap_seed, _DefaultInt) else bootstrap_seed
            )
            if not isinstance(resolved_bootstrap_seed, Integral) or isinstance(
                resolved_bootstrap_seed, bool
            ):
                raise TypeError("bootstrap_seed must be an integer")
            resolved_bootstrap_seed = int(resolved_bootstrap_seed)

        self.inference_method = normalized_inference
        self.n_bootstrap = resolved_n_bootstrap
        self.bootstrap_seed = resolved_bootstrap_seed
        self.use_augmented_estimator = use_augmented_estimator
        if calibration_provenance is not None and reward_calibrator is None:
            raise ValueError(
                "calibration_provenance requires a fitted reward_calibrator"
            )
        self._provenance_explicit = calibration_provenance is not None
        self._provenance_linkage_validated = self._provenance_explicit
        self.calibration_provenance = calibration_provenance
        if self.calibration_provenance is None and reward_calibrator is not None:
            try:
                self.calibration_provenance = (
                    CalibrationProvenance.from_fitted_calibrator(reward_calibrator)
                )
            except ValueError:
                self.calibration_provenance = None
        if (
            self.calibration_provenance is not None
            and self._provenance_explicit
            and reward_calibrator is not None
        ):
            validate_calibration_provenance(
                self.calibration_provenance, reward_calibrator
            )
        self.label_design = label_design or LabelDesign()
        self._policy_data: Dict[str, PolicyData] = {}
        self._fresh_draws: Dict[str, Any] = {}  # Storage for fresh draws
        self._eval_table: Optional[Any] = None
        self._last_point: Optional[DirectPointEstimate] = None
        self._legacy_linkage: Optional[Dict[str, Any]] = None
        # Cache of the OUA leave-fold estimate matrix; invalidated whenever
        # the inputs it was computed from change (fit / add_fresh_draws).
        self._oracle_jackknife_matrix_cache: Optional[np.ndarray] = None
        # Per-policy labelled-cluster inference state of the last analytic
        # estimate (issue #60); reset by every estimate() call.
        self._labelled_inference: Dict[str, Dict[str, Any]] = {}

    @property
    def is_fitted(self) -> bool:
        """Check if estimator has been fitted."""
        return self._fitted

    def _validate_fitted(self) -> None:
        """Ensure estimator is fitted before making predictions."""
        if not self._fitted:
            raise RuntimeError("Estimator must be fitted before calling estimate()")

    def fit_and_estimate(self) -> EstimationResult:
        """Convenience method to fit and estimate in one call."""
        self.fit()
        return self.estimate()

    def get_diagnostics(self) -> Optional[Any]:
        """Get the diagnostics from the last estimation.

        Returns:
            Diagnostics if estimate() has been called, None otherwise
        """
        if self._results and self._results.diagnostics:
            return self._results.diagnostics
        return None

    @property
    def _method_name(self) -> str:
        """Method label reflecting whether rewards are actually calibrated.

        Without a reward calibrator the estimator averages raw judge scores,
        so labeling the result 'calibrated_direct' would be misleading.
        """
        routes = self._point_routes()
        if routes and all(route == "direct_oracle" for route in routes):
            return "direct_oracle"
        if self.reward_calibrator is not None:
            return "calibrated_direct"
        if any(route == "direct_oracle" for route in routes):
            return "mixed_direct"
        return "naive_direct"

    def add_fresh_draws(self, policy: str, fresh_draws: Any) -> None:
        """Add fresh draws for a target policy.

        Args:
            policy: Target policy name
            fresh_draws: FreshDrawDataset with responses from the policy
        """
        self._fresh_draws[policy] = fresh_draws
        # New evaluation data invalidates any cached OUA jackknife matrix.
        self._oracle_jackknife_matrix_cache = None
        logger.info(
            f"Added fresh draws for policy '{policy}': "
            f"{len(fresh_draws.samples)} samples"
        )

    def _ordered_fresh_draws(self) -> Dict[str, Any]:
        """Return evaluation draws in the public target-policy order."""
        return {policy: self._fresh_draws[policy] for policy in self.target_policies}

    def _build_eval_table(
        self, *, couple_policy_prompts: bool = True
    ) -> DirectEvalTable:
        """Build a row table in target order, optionally decoupling policies."""
        covariate_names = (
            self.reward_calibrator.covariate_names
            if self.reward_calibrator is not None
            and hasattr(self.reward_calibrator, "covariate_names")
            else None
        )
        table = build_direct_eval_table(
            fresh_draws_per_policy=self._ordered_fresh_draws(),
            covariate_names=covariate_names,
        )
        if couple_policy_prompts or len(self.target_policies) < 2:
            return table

        cluster_by_policy_prompt: Dict[Tuple[int, str], int] = {}
        independent_cluster_ids: List[int] = []
        for policy_index, prompt_id in zip(
            table.policy_indices, table.prompt_id_strings
        ):
            key = (int(policy_index), str(prompt_id))
            if key not in cluster_by_policy_prompt:
                cluster_by_policy_prompt[key] = len(cluster_by_policy_prompt)
            independent_cluster_ids.append(cluster_by_policy_prompt[key])

        return DirectEvalTable(
            prompt_ids=np.asarray(independent_cluster_ids, dtype=np.int64),
            prompt_id_strings=list(table.prompt_id_strings),
            policy_indices=table.policy_indices,
            judge_scores=table.judge_scores,
            oracle_labels=table.oracle_labels,
            oracle_mask=table.oracle_mask,
            covariates=table.covariates,
            covariate_names=table.covariate_names,
            row_keys=list(table.row_keys) if table.row_keys is not None else None,
            row_keys_synthesized=table.row_keys_synthesized,
            policy_names=list(table.policy_names),
        )

    def _point_routes(self) -> List[str]:
        if self._last_point is None:
            return []
        return [str(route) for route in self._last_point.diagnostics.get("routes", [])]

    def _route_for_policy(self, policy: str) -> Optional[str]:
        try:
            index = self.target_policies.index(policy)
        except ValueError:
            return None
        routes = self._point_routes()
        return routes[index] if index < len(routes) else None

    def _level_gate_scope(
        self, policy: str, finding: str
    ) -> Tuple[bool, Optional[str]]:
        """Whether a calibration-map finding applies to this policy's level."""
        checks: Dict[str, Dict[str, Any]] = getattr(self, "_correction_checks", {})
        return level_gate_scope(
            self._route_for_policy(policy), checks.get(policy), finding
        )

    def _all_policies_have_complete_oracle_coverage(self) -> bool:
        return bool(self.target_policies) and all(
            bool(self._fresh_draws[policy].samples)
            and all(
                sample.oracle_label is not None
                for sample in self._fresh_draws[policy].samples
            )
            for policy in self.target_policies
        )

    def _calibration_overlaps_evaluation(self) -> Tuple[bool, int]:
        """Check if calibration and evaluation data are coupled.

        Coupling occurs when oracle labels used for calibration come from
        prompts that are also in the evaluation set. Joint refit bootstrap
        represents that dependence directly; the analytic path records the
        overlap and uses the additive decomposition validated on the paper's
        shared-prompt Arena grid.

        Returns:
            Tuple of (coupled: bool, overlap_count: int)
            - coupled: True if there's any cluster overlap
            - overlap_count: Number of clusters that appear in both sets
        """
        if (
            self.reward_calibrator is None
            or self._all_policies_have_complete_oracle_coverage()
        ):
            return False, 0

        # Explicit provenance is authoritative.  Legacy direct constructor
        # calls lack row roles, so retain the historical heuristic only for
        # their metadata/auto-routing.
        cal_clusters: set = set()
        eval_clusters: set = set()

        for fd in self._fresh_draws.values():
            for sample in fd.samples:
                eval_clusters.add(sample.prompt_id)
                if not self._provenance_explicit and sample.oracle_label is not None:
                    cal_clusters.add(sample.prompt_id)

        if self._provenance_explicit and self.calibration_provenance is not None:
            # Every calibration fit row can couple through its prompt:
            # evaluation-linked rows trivially, and external-role rows whenever
            # the same prompt also appears in the evaluation frame (the common
            # workflow of an oracle slice drawn on the fresh-draw prompts).
            # Role does not matter for overlap — a shared prompt induces
            # calibration/evaluation covariance either way.
            for prompt_id in self.calibration_provenance.prompt_ids:
                cal_clusters.add(prompt_id)

        # Compute intersection
        overlap = cal_clusters & eval_clusters
        coupled = len(overlap) > 0

        return coupled, len(overlap)

    def _should_use_bootstrap(self) -> Tuple[bool, str]:
        """Determine if bootstrap inference should be used.

        Bootstrap is preferred when:
        1. inference_method == "bootstrap" (explicit request)
        2. inference_method == "auto" AND:
           - G < 20 clusters (cluster asymptotics unreliable), OR
           - Calibration is coupled with evaluation (joint refitting represents
             the dependence directly)

        Returns:
            Tuple of (use_bootstrap: bool, reason: str)
        """
        if self.inference_method == "bootstrap":
            return True, "explicitly requested"

        if self.inference_method == "cluster_robust":
            coupled, overlap = self._calibration_overlaps_evaluation()
            if (
                coupled
                and self.reward_calibrator is not None
                and not self._all_policies_have_complete_oracle_coverage()
            ):
                logger.info(
                    "The analytic path is using the paper-validated additive "
                    "cluster-robust + oracle-jackknife decomposition "
                    f"with {overlap} calibration/evaluation prompt cluster(s) "
                    "in common. Request inference_method='bootstrap' (or "
                    "'auto') when joint refit resampling is desired."
                )
            reason = (
                "cluster_robust explicitly requested"
                if self._inference_method_explicit
                else "default cluster_robust"
            )
            return False, reason

        # Auto mode: check conditions
        if self.inference_method == "auto":
            # Check number of clusters
            n_clusters = len(
                set().union(
                    *[
                        set(
                            fd.prompt_ids
                            if hasattr(fd, "prompt_ids")
                            else [s.prompt_id for s in fd.samples]
                        )
                        for fd in self._fresh_draws.values()
                    ]
                )
            )

            if n_clusters < 20:
                return True, f"few clusters (G={n_clusters} < 20)"

            # Check coupling
            coupled, overlap = self._calibration_overlaps_evaluation()
            if coupled:
                return (
                    True,
                    f"calibration/evaluation coupled ({overlap} overlapping clusters)",
                )

            return False, "sufficient clusters and no coupling detected"

        # Should be unreachable due to validation in __init__
        raise ValueError(
            f"Invalid inference_method '{self.inference_method}'. "
            f"Expected one of: {', '.join(sorted(self._VALID_INFERENCE_METHODS))}"
        )

    def _eval_oracle_count(self) -> int:
        """Number of oracle-labeled samples in the evaluation fresh draws."""
        return sum(
            1
            for fd in self._fresh_draws.values()
            for sample in fd.samples
            if sample.oracle_label is not None
        )

    def _oracle_coverage_for_oua(self) -> Optional[float]:
        """Oracle coverage consulted by the 100%-coverage OUA skip.

        The skip exists because rewards on labeled eval rows are the
        labels themselves, so the IF variance already carries the reward
        noise. It therefore applies only when the oracle labels live in
        THIS evaluation data: with a separate calibration source and
        label-free fresh draws, the calibrator's coverage describes the
        calibration dataset, not the eval set — eval rewards are f̂(S_eval)
        and the calibrator's finite-sample uncertainty must still be added
        via the jackknife, so report no coverage and keep the OUA active.
        """
        n_total = sum(len(fd.samples) for fd in self._fresh_draws.values())
        if n_total == 0:
            return None
        n_labeled = self._eval_oracle_count()
        if n_labeled == 0:
            return None
        return n_labeled / n_total

    def _bootstrap_fallback_reason(self) -> Optional[str]:
        """Why bootstrap cannot run on this data (None when it can).

        Refit bootstrap requires the exact calibration rows. Explicit
        provenance is preferred; JudgeCalibrator retains compact fit rows for
        backwards-compatible direct construction. If neither is available,
        return the strongest valid analytic artifact rather than inventing a
        bootstrap calibration sample.
        """
        if (
            self.reward_calibrator is not None
            and self.calibration_provenance is not None
        ):
            return None

        if self.reward_calibrator is not None:
            logger.warning(
                "bootstrap requires the exact rows used to fit the calibrator; "
                "falling back to cluster-robust SEs with oracle-jackknife "
                "because calibration provenance is unavailable"
            )
            return "calibration_provenance_unavailable"

        if self._all_policies_have_complete_oracle_coverage():
            # The bootstrap point functional routes every policy directly to
            # observed oracle outcomes, so no calibrator or fit provenance is
            # needed.
            return None

        # No calibrator and at least one policy needs a judge-score plug-in.
        logger.warning(
            "bootstrap without a fitted calibrator requires complete evaluation "
            "oracle coverage for every policy; falling back to cluster-robust "
            "inference for the mixed/uncalibrated routes"
        )
        return "calibrator_unavailable_for_non_oracle_routes"

    def _covariate_matrix(self, policy: str) -> Optional[np.ndarray]:
        """Extract the calibrator's covariates from a policy's fresh draws.

        Returns None when the calibrator needs no covariates. Raises an
        actionable error when a needed covariate is missing from a sample's
        metadata — CJE never NaN-fills missing covariates.
        """
        covariate_names: List[str] = []
        if self.reward_calibrator is not None and hasattr(
            self.reward_calibrator, "covariate_names"
        ):
            covariate_names = self.reward_calibrator.covariate_names or []
        if not covariate_names:
            return None

        fresh_draws = self._fresh_draws[policy]
        rows: List[List[float]] = []
        for sample in fresh_draws.samples:
            row = []
            for cov_name in covariate_names:
                if cov_name not in sample.metadata:
                    raise ValueError(
                        f"Covariate '{cov_name}' not found in fresh draw metadata "
                        f"for policy '{policy}', sample {sample.prompt_id}. "
                        f"Available metadata: {list(sample.metadata.keys())}"
                    )
                row.append(sample.metadata[cov_name])
            rows.append(row)
        return np.array(rows)

    def fit(self) -> None:
        """Prepare data for each policy using fresh draws.

        Direct mode requires fresh draws for each target policy.
        """
        # Refitting recomputes the evaluation table, so any OUA jackknife
        # matrix cached from a previous fit is stale.
        self._oracle_jackknife_matrix_cache = None

        # Verify we have fresh draws for all policies
        missing_policies = set(self.target_policies) - set(self._fresh_draws.keys())
        if missing_policies:
            raise ValueError(
                f"Direct mode requires fresh draws for all target policies. "
                f"Missing fresh draws for: {missing_policies}. "
                f"Provide fresh_draws_dir or fresh_draws_data."
            )

        # Get data for each policy from fresh draws
        for policy in self.target_policies:
            fresh_draws = self._fresh_draws[policy]

            judge_scores = np.array(
                [sample.judge_score for sample in fresh_draws.samples], dtype=float
            )
            prompt_ids = [sample.prompt_id for sample in fresh_draws.samples]
            covariates = self._covariate_matrix(policy)

            # Calibrate judge scores to rewards (one vectorized call per
            # policy); without a calibrator use judge scores directly.
            if self.reward_calibrator is not None:
                rewards = np.clip(
                    self.reward_calibrator.predict(judge_scores, covariates=covariates),
                    0.0,
                    1.0,
                )
            else:
                rewards = judge_scores.copy()

            self._policy_data[policy] = PolicyData(
                policy=policy,
                judge_scores=judge_scores,
                calibrated_rewards=np.asarray(rewards, dtype=float),
                prompt_ids=prompt_ids,
            )

            logger.info(
                f"Loaded fresh draws for policy '{policy}': {len(rewards)} samples"
            )

        self._eval_table = self._build_eval_table()
        self._resolve_legacy_evaluation_linkage()

        self._fitted = True
        logger.info(
            f"Prepared data for {len(self._policy_data)} policies from fresh draws"
        )

    def _resolve_legacy_evaluation_linkage(self) -> None:
        """Link retained legacy fit rows only when every match is unique.

        High-level analysis always passes explicit provenance. This narrow
        compatibility bridge handles older direct constructors that fitted a
        calibrator from the same labeled fresh draws but could not declare row
        roles. Ambiguous or partial matches remain external; the attempt and
        its outcome are recorded in result metadata under
        'legacy_calibration_linkage'.
        """
        if (
            self._provenance_explicit
            or self.calibration_provenance is None
            or self._eval_table is None
            or self._eval_table.row_keys is None
        ):
            return
        table = self._eval_table
        n_provenance_rows = len(self.calibration_provenance.judge_scores)
        outcome: Dict[str, Any] = {
            "attempted": True,
            "succeeded": False,
            "n_calibration_rows": n_provenance_rows,
            "n_matched": 0,
            "failure_reason": None,
        }
        self._legacy_linkage = outcome
        matched_keys: List[Optional[Tuple[str, str, int]]] = []
        used_rows: set = set()
        for score, label, prompt_id in zip(
            self.calibration_provenance.judge_scores,
            self.calibration_provenance.oracle_labels,
            self.calibration_provenance.prompt_ids,
        ):
            candidates = [
                row
                for row in range(len(table.judge_scores))
                if row not in used_rows
                and table.oracle_mask[row]
                and table.prompt_id_strings[row] == prompt_id
                and np.isclose(table.judge_scores[row], score)
                and np.isclose(table.oracle_labels[row], label)
            ]
            if len(candidates) != 1:
                reason = (
                    "no_matching_evaluation_row"
                    if not candidates
                    else "ambiguous_match_multiple_evaluation_rows"
                )
                outcome["n_matched"] = len(matched_keys)
                outcome["failure_reason"] = reason
                outcome["unmatched_prompt_id"] = str(prompt_id)
                logger.warning(
                    "Legacy calibration linkage failed (%s) for prompt_id %r "
                    "after matching %d of %d calibrator fit rows. All fit rows "
                    "remain 'external': residual augmentation is disabled and "
                    "the bootstrap treats the calibration frame as independent "
                    "of the evaluation frame, so the reported estimate and SE "
                    "can differ from an otherwise identical run where linkage "
                    "succeeds. Pass explicit CalibrationProvenance to pin the "
                    "estimand.",
                    reason,
                    prompt_id,
                    len(matched_keys),
                    n_provenance_rows,
                )
                return
            row = candidates[0]
            used_rows.add(row)
            matched_keys.append(table.row_keys[row])

        outcome["succeeded"] = True
        outcome["n_matched"] = len(matched_keys)
        self.calibration_provenance = CalibrationProvenance(
            judge_scores=self.calibration_provenance.judge_scores,
            oracle_labels=self.calibration_provenance.oracle_labels,
            prompt_ids=self.calibration_provenance.prompt_ids,
            covariates=self.calibration_provenance.covariates,
            row_roles=["evaluation"] * len(matched_keys),
            evaluation_keys=matched_keys,
            sample_weights=self.calibration_provenance.sample_weights,
        )
        self._provenance_linkage_validated = True

    def _effective_augmentation(self) -> bool:
        """Whether residual augmentation has a defensible provenance contract."""
        if not self.use_augmented_estimator:
            return False
        if self.label_design.kind == "targeted_unknown":
            return True  # The point routine records an explicit plug-in route.
        if self._eval_table is not None:
            full_coverage = []
            for policy_index in range(self._eval_table.n_policies):
                rows = self._eval_table.policy_indices == policy_index
                full_coverage.append(
                    bool(np.any(rows) and np.all(self._eval_table.oracle_mask[rows]))
                )
            if all(full_coverage):
                return False
        if self.reward_calibrator is None:
            return False
        if self._provenance_linkage_validated:
            return True
        logger.warning(
            "Residual augmentation was requested without explicit calibration "
            "provenance. Returning the calibrated plug-in estimator; pass "
            "CalibrationProvenance to distinguish external and evaluation-linked "
            "fit rows."
        )
        return False

    def _compute_point_estimate(self) -> DirectPointEstimate:
        """Run the single point-estimator implementation on observed data."""
        if self._eval_table is None:
            raise RuntimeError("Evaluation table is unavailable; call fit() first")
        eval_table = self._eval_table
        if self.reward_calibrator is None:
            calibrated = eval_table.judge_scores.astype(float, copy=True)
            residual_predictions = calibrated.copy()
        else:
            calibrated = np.clip(
                self.reward_calibrator.predict(
                    eval_table.judge_scores, covariates=eval_table.covariates
                ),
                0.0,
                1.0,
            )
            residual_predictions = residual_predictions_for_evaluation(
                self.reward_calibrator,
                calibrated,
                eval_table,
                (
                    self.calibration_provenance
                    if self._provenance_linkage_validated
                    else None
                ),
            )

        point = compute_direct_point_estimate(
            calibrated,
            eval_table,
            residual_predictions,
            self.label_design,
            use_augmented_estimator=self._effective_augmentation(),
            correction_weight=self.correction_weight,
        )
        point.diagnostics["mirrored_pairs"] = [
            mirrored_pairs(
                eval_table.judge_scores[rows],
                eval_table.oracle_labels[rows],
                eval_table.prompt_ids[rows],
            )
            for rows in (
                eval_table.policy_indices == index
                for index in range(eval_table.n_policies)
            )
        ]
        # A plug-in estimate borrows its calibration: when the labels behind it all
        # agree, every prediction is that one value.
        fitted = self.calibration_provenance
        borrowed = (
            None
            if fitted is None
            else identical_outcomes(
                fitted.oracle_labels,
                np.ones(len(fitted.oracle_labels)),
                np.asarray(fitted.prompt_ids),
            )
        )
        if borrowed is not None:
            point.diagnostics["identical_outcomes"] = [
                own if route in ("direct_oracle", "augmented") else dict(borrowed)
                for own, route in zip(
                    point.diagnostics["identical_outcomes"],
                    point.diagnostics["routes"],
                )
            ]
        self._last_point = point
        constant = [
            name
            for name, flag in zip(
                eval_table.policy_names,
                point.diagnostics.get("labelled_outcomes_constant", []),
            )
            if flag
        ]
        if constant:
            logger.warning(
                "Every labelled outcome is identical for policy/policies %s: the "
                "residual correction and its standard error rest on no outcome "
                "variation in the labels, so these intervals show only what that "
                "many labels rule out. Label more rows if the outcome is rare; for a "
                "yes/no outcome see cje.stratified_rate_ci.",
                ", ".join(constant),
            )
        for name, note in self._label_caveats().items():
            if name not in constant:
                logger.warning("Policy '%s': %s.", name, note)
        return point

    def _label_caveats(self) -> Dict[str, str]:
        """What is wrong with each affected policy's labels (`label_caveats`)."""
        if self._last_point is None:
            return {}
        return label_caveats(self._last_point.diagnostics, self.target_policies)

    def _mirrored_policies(self) -> List[str]:
        """Policies whose rows cancel within every prompt: they get no interval."""
        flags = (
            self._last_point.diagnostics.get("mirrored_pairs", [])
            if self._last_point is not None
            else []
        )
        return [
            name
            for name, flag in zip(self.target_policies, flags)
            if flag == "within_prompts"
        ]

    def _assemble_result(
        self,
        estimates: List[float],
        standard_errors: List[float],
        n_samples_used: Dict[str, int],
        influence_functions: Dict[str, np.ndarray],
        method: str,
        extra_metadata: Dict[str, Any],
    ) -> EstimationResult:
        """Shared result assembly for the analytic and bootstrap paths.

        Builds diagnostics, the common Direct-mode metadata (including
        se_methods / n_clusters on BOTH paths), the prompts_aligned check,
        and the reliability gates, then constructs the EstimationResult.
        """
        diagnostics = self._build_diagnostics(
            list(estimates), list(standard_errors), n_samples_used
        )

        metadata: Dict[str, Any] = {
            "mode": "direct",
            "estimand": "on-policy evaluation on provided prompts",
            "caveat": "Does not estimate counterfactual deployment value. Evaluates each policy on the evaluation set.",
            "target_policies": list(self.target_policies),
            "paired_comparison": self.paired_comparison,
            "se_methods": getattr(self, "_se_methods", {}),
            "n_clusters": getattr(self, "_n_clusters", {}),
            "label_design": self.label_design.kind,
        }
        metadata.update(extra_metadata)
        if self._legacy_linkage is not None:
            metadata["legacy_calibration_linkage"] = dict(self._legacy_linkage)
        if self.label_design.kind == "targeted_unknown":
            metadata.setdefault("limitations", []).append(
                "Oracle labels were targeted with unknown inclusion "
                "probabilities; residual augmentation was disabled and partial-"
                "coverage policies use the calibrated plug-in estimator."
            )

        # Check if prompts are aligned across policies
        if self.paired_comparison and len(self._policy_data) > 1:
            prompt_sets = [set(pd.prompt_ids) for pd in self._policy_data.values()]
            if all(ps == prompt_sets[0] for ps in prompt_sets):
                metadata["prompts_aligned"] = True
                metadata["n_prompts"] = len(prompt_sets[0])
                logger.info(
                    f"Prompts aligned across all {len(self._policy_data)} policies. "
                    f"Paired comparisons available."
                )
            else:
                metadata["prompts_aligned"] = False
                logger.warning(
                    "Prompts not fully aligned across policies. "
                    "Paired comparisons not available."
                )

        # Boundary gate: coverage badges + reliability gates for the CLI
        self._attach_reliability_metadata(metadata, diagnostics)

        # Typed CI record (metadata mirrors stay the serialized source of
        # truth). Bootstrap results carry their precomputed percentile CIs
        # here; the analytic path fills ci_info in _store_df_info once the
        # OUA-adjusted degrees of freedom are known.
        ci_info: Optional[CIInfo] = None
        boot_ci = extra_metadata.get("bootstrap_ci")
        if isinstance(boot_ci, dict) and boot_ci.get("method") == "percentile":
            ci_info = CIInfo(
                method="percentile",
                alpha=float(boot_ci.get("alpha", 0.05)),
                lower=[float(v) for v in boot_ci["lower"]],
                upper=[float(v) for v in boot_ci["upper"]],
                df_per_policy=None,
            )

        result = EstimationResult(
            estimates=np.array(estimates),
            standard_errors=np.array(standard_errors),
            n_samples_used=n_samples_used,
            method=method,
            influence_functions=influence_functions,
            diagnostics=diagnostics,
            metadata=metadata,
            ci_info=ci_info,
        )
        self._results = result
        return result

    def estimate(self) -> EstimationResult:
        """Compute calibrated direct estimates for all policies.

        Returns:
            EstimationResult with:
                - estimates: Mean calibrated reward for each policy
                - standard_errors: Including calibration uncertainty via the oracle jackknife (or bootstrap)
                - diagnostics: Simplified (no weight metrics)
                - metadata: Mode info and caveats
        """
        self._validate_fitted()
        self._labelled_inference = {}

        # Check if bootstrap should be used — and whether it CAN run on
        # this data (zero eval-oracle rows would skip every replicate and
        # quietly return NaN estimates; see _bootstrap_fallback_reason).
        use_bootstrap, bootstrap_reason = self._should_use_bootstrap()
        bootstrap_fallback: Optional[str] = None
        if use_bootstrap:
            bootstrap_fallback = self._bootstrap_fallback_reason()
            if bootstrap_fallback is None:
                return self._estimate_with_bootstrap(bootstrap_reason)

        # Standard estimation path (cluster-robust SE + oracle jackknife)
        point = self._compute_point_estimate()
        estimates = []
        standard_errors = []
        n_samples_used = {}
        influence_functions = {}

        for policy_index, policy in enumerate(self.target_policies):
            if policy not in self._policy_data:
                logger.warning(f"No data for policy '{policy}', using NaN")
                estimates.append(np.nan)
                standard_errors.append(np.nan)
                n_samples_used[policy] = 0
                continue

            pdata = self._policy_data[policy]

            estimate = float(point.estimates[policy_index])
            pseudo_outcomes = point.pseudo_outcomes[policy_index]

            # Row contributions from the same point estimator used by the
            # bootstrap (raw oracle, augmented, or plug-in by policy route).
            if_values = pseudo_outcomes - estimate
            influence_functions[policy] = if_values

            # Prompt is the sampling unit on every analytic path, including a
            # single policy and unaligned policy samples.
            n = len(pseudo_outcomes)
            from ..diagnostics.robust_inference import cluster_robust_se

            unique_prompts = sorted(set(pdata.prompt_ids))
            prompt_to_cluster = {pid: i for i, pid in enumerate(unique_prompts)}
            cluster_ids = np.asarray(
                [prompt_to_cluster[pid] for pid in pdata.prompt_ids], dtype=int
            )
            n_clusters = len(unique_prompts)
            df_cluster = max(n_clusters - 1, 0)
            se_method = "cluster_robust"
            if n_clusters < 2:
                se = float("nan")
                se_method = "unavailable_one_cluster"
                logger.warning(
                    f"Policy '{policy}' has one unique prompt cluster; returning "
                    "the point estimate with SE unavailable. Row-level IID "
                    "inference is not a valid fallback."
                )
            else:
                res = cluster_robust_se(
                    data=if_values,
                    cluster_ids=cluster_ids,
                    statistic_fn=lambda x: np.mean(x),
                    influence_fn=lambda x: x,
                    alpha=0.05,
                )
                se = float(res["se"])
                n_clusters = int(res["n_clusters"])
                df_cluster = int(res["df"])
                # Augmented policies under representative labels take their
                # df from labelled clusters (issue #60).
                labelled = self._labelled_cluster_inference(
                    policy, policy_index, point, if_values, cluster_ids
                )
                if labelled is not None:
                    self._labelled_inference[policy] = labelled
                    if labelled["df"] is None:
                        se = float("nan")
                        se_method = "unavailable_too_few_labelled_clusters"
                    else:
                        se = float(np.sqrt(labelled["sampling_variance"]))
                        df_cluster = int(labelled["df"])

            if policy in self._mirrored_policies():
                se = float("nan")
                se_method = "unavailable_mirrored_pairs"

            # Store SE method and DF for this policy (used in metadata and CI computation later)
            if not hasattr(self, "_se_methods"):
                self._se_methods = {}
                self._n_clusters = {}
                self._df_cluster = {}
            self._se_methods[policy] = se_method
            self._n_clusters[policy] = n_clusters
            self._df_cluster[policy] = df_cluster

            estimates.append(estimate)
            standard_errors.append(se)
            n_samples_used[policy] = n

            logger.info(
                f"Direct estimate for '{policy}': {estimate:.4f} ± {se:.4f} "
                f"(n={n}, method={se_method})"
            )

        coupled, coupling_overlap = self._calibration_overlaps_evaluation()
        unavailable_reasons: Dict[str, str] = {}
        for policy in self.target_policies:
            policy_se_method = getattr(self, "_se_methods", {}).get(policy)
            if policy_se_method == "unavailable_one_cluster":
                unavailable_reasons[policy] = "one_cluster"
            elif policy_se_method == "unavailable_too_few_labelled_clusters":
                unavailable_reasons[policy] = "too_few_labelled_clusters"
            elif policy_se_method == "unavailable_mirrored_pairs":
                unavailable_reasons[policy] = "mirrored_pairs"
        extra_metadata: Dict[str, Any] = {
            "inference": {
                "method": "cluster_robust",
                "requested_method": self.inference_method,
                "defaulted": not self._inference_method_explicit,
                "selection_reason": bootstrap_reason,
                "coupled": coupled,
                "coupling_overlap": coupling_overlap,
            },
            "se_components": {
                "includes_oracle_uncertainty": False,  # Will be set to True by _apply_oua_jackknife()
                "includes_mc_variance": False,
            },
            "point_estimator": point.diagnostics,
            "calibration_provenance": (
                self.calibration_provenance.summary()
                if self.calibration_provenance is not None
                else None
            ),
            "calibration_provenance_explicit": self._provenance_explicit,
            # Mirror the bootstrap contract: policies whose SE is unavailable
            # (fewer than two independent evaluation clusters, or too few
            # labelled clusters for the residual correction's interval) are
            # listed so compare_policies refuses pairs involving them instead
            # of returning an anti-conservative difference SE.
            "inference_unavailable_policies": [
                policy
                for policy in self.target_policies
                if policy in unavailable_reasons
            ],
            "inference_unavailable_reasons": unavailable_reasons,
        }

        # Record a bootstrap-to-cluster-robust downgrade so the SE basis
        # is visible in results, not just in a log line
        if bootstrap_fallback is not None:
            extra_metadata["inference"]["fallback_reason"] = bootstrap_fallback

        result = self._assemble_result(
            estimates=estimates,
            standard_errors=standard_errors,
            n_samples_used=n_samples_used,
            influence_functions=influence_functions,
            method=self._method_name,
            extra_metadata=extra_metadata,
        )

        # Apply oracle-jackknife inference (adds calibration uncertainty)
        self._apply_oua_jackknife(result)

        # Store DF info for t-based CIs (computed automatically by EstimationResult.confidence_interval())
        self._store_df_info(result, sampling_ses=standard_errors)

        # Store per-pair difference SEs (pairing-aware sampling SE + OUA
        # variance of the difference) for compare_policies. Uses the
        # pre-OUA sampling SEs — the OUA term enters per pair as the
        # jackknife variance of the DIFFERENCE, not per policy.
        if len(self.target_policies) > 1:
            self._store_pairwise_inference(result, sampling_ses=standard_errors)

        return result

    def _labelled_cluster_inference(
        self,
        policy: str,
        policy_index: int,
        point: DirectPointEstimate,
        if_values: np.ndarray,
        cluster_ids: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        """Labelled-cluster sampling variance and df of an augmented policy.

        Under representative labels the residual correction is a mean over
        the policy's labelled prompt clusters, which carry most of the
        pseudo-outcome variance at small label counts. Its interval therefore
        takes ``n_L - q`` degrees of freedom (``n_L`` labelled clusters, ``q``
        parameters the correction fits on them: the mean residual, plus the
        slope for the tuned weight) and inflates the labelled clusters' part
        of the CRV1 variance by ``n_L / (n_L - q)`` (issue #60). ``df`` is
        None when ``n_L - q < 1``: no interval is available.

        Returns None where this does not apply: routes other than
        ``augmented`` and label designs other than ``representative`` (the
        known-propensity pseudo-outcome is uncentred and fits no mean). The
        caller handles fewer than two clusters first. The record is estimator
        state; only its scale-free fields reach result metadata.
        """
        routes = point.diagnostics.get("routes") or []
        route = routes[policy_index] if policy_index < len(routes) else None
        if route != "augmented" or self.label_design.kind != "representative":
            return None
        table = self._eval_table
        if table is None:
            return None
        rows = np.flatnonzero(table.policy_indices == policy_index)
        labelled_mask = np.asarray(table.oracle_mask[rows], dtype=bool)
        labelled_rows = rows[labelled_mask]
        reasons = point.diagnostics.get("correction_weight_reasons") or []
        q = correction_fitted_parameters(
            reasons[policy_index] if policy_index < len(reasons) else None
        )
        split = labelled_cluster_crv1(if_values, cluster_ids, labelled_mask)
        n_labelled = int(split["n_labelled_clusters"])
        variance, df = labelled_cluster_variance(
            split["v_labelled"], split["v_unlabelled"], n_labelled, q, inflate=True
        )
        crv1 = split["v_labelled"] + split["v_unlabelled"]
        coupled, coupled_fraction = self._labels_coupled(labelled_rows)
        if df is None:
            logger.warning(
                f"Policy '{policy}' has {n_labelled} labelled prompt cluster(s) "
                f"and its residual correction fits {q} parameter(s) on them, "
                "which leaves no degrees of freedom for an interval; returning "
                "the point estimate with SE unavailable. Label at least "
                f"{q + 1} prompts for this policy."
            )
        elif df < 5:
            logger.warning(
                f"Policy '{policy}': n_L-q = {df} ({n_labelled} labelled prompt "
                f"cluster(s), {q} fitted parameter(s)): the interval uses t_{df} "
                "and is very wide; label more prompts."
            )
        return {
            "n_labelled_clusters": n_labelled,
            "fitted_parameters": q,
            "df": df,
            "variance_inflation": (n_labelled / df if df is not None else float("nan")),
            "labelled_variance_share": (
                float(split["v_labelled"] / crv1) if crv1 > 0 else float("nan")
            ),
            "labels_coupled": coupled,
            "labels_coupled_fraction": coupled_fraction,
            "labelled_prompts": {
                str(table.prompt_id_strings[row]) for row in labelled_rows
            },
            "v_labelled": float(split["v_labelled"]),
            "v_unlabelled": float(split["v_unlabelled"]),
            "sampling_variance": variance,
            # The unadjusted interval's CRV1 df, which caps the labelled df.
            "df_unadjusted": max(int(split["n_clusters"]) - 1, 1),
        }

    def _labels_coupled(self, labelled_rows: np.ndarray) -> Tuple[bool, float]:
        """Whether a policy's labelled rows also fitted the calibrator.

        True when calibration linkage is validated and every labelled row is
        an evaluation-linked calibration fit row (its residual prediction is
        then out-of-fold). Also returns the linked fraction of the labelled
        rows. Diagnostic only: the interval does not depend on it.
        """
        table = self._eval_table
        n_labelled = len(labelled_rows)
        if n_labelled == 0 or table is None or table.row_keys is None:
            return False, 0.0
        provenance = self.calibration_provenance
        linked: set = set()
        if provenance is not None:
            linked = {
                key
                for role, key in zip(
                    provenance.row_roles or [], provenance.evaluation_keys or []
                )
                if role == "evaluation" and key is not None
            }
        n_linked = sum(1 for row in labelled_rows if table.row_keys[int(row)] in linked)
        coupled = bool(self._provenance_linkage_validated and n_linked == n_labelled)
        return coupled, float(n_linked / n_labelled)

    def _apply_oua_jackknife(self, result: EstimationResult) -> None:
        """Apply the oracle jackknife for calibration-aware inference.

        This method adds oracle uncertainty to standard_errors in-place, accounting
        for finite-sample uncertainty in the learned reward calibrator f̂(S).

        Args:
            result: EstimationResult with standard_errors to augment
        """
        if not (self.oua_jackknife and self.reward_calibrator is not None):
            return

        # Check if oracle variance is already included (e.g., by the
        # bootstrap inference path, which refits the calibrator per replicate)
        if isinstance(result.metadata, dict) and result.metadata.get(
            "se_components", {}
        ).get("includes_oracle_uncertainty"):
            # Oracle variance already included in standard_errors
            return

        var_oracle_map: Dict[str, float] = {}
        jk_counts: Dict[str, int] = {}
        status_by_policy: Dict[str, str] = {}
        skipped_by_policy: Dict[str, str] = {}
        any_applied = False

        for i, policy in enumerate(self.target_policies):
            route = self._route_for_policy(policy)
            var_orc = 0.0
            K = 0
            if route == "direct_oracle":
                status_by_policy[policy] = "skipped_direct_oracle"
                skipped_by_policy[policy] = "100% evaluation oracle coverage"
            else:
                try:
                    jack = self.get_oracle_jackknife(policy)
                except Exception as exc:
                    logger.debug("Oracle jackknife unavailable for %s: %s", policy, exc)
                    jack = None
                if jack is not None and len(jack) >= 2:
                    K = len(jack)
                    var_orc = oracle_jackknife_variance(jack)
                    status_by_policy[policy] = "applied"
                    any_applied = True
                    if i < len(result.standard_errors):
                        se_base = float(result.standard_errors[i])
                        df_cluster = getattr(self, "_df_cluster", {}).get(policy, 1)
                        se_total, _ = combine_cluster_and_oracle(
                            se_base, df_cluster, var_orc, K
                        )
                        result.standard_errors[i] = se_total
                else:
                    status_by_policy[policy] = "unavailable"
                    skipped_by_policy[policy] = getattr(
                        self,
                        "_oracle_jackknife_unavailable_reason",
                        "fewer than two fitted calibration fold models",
                    )

            var_oracle_map[policy] = float(var_orc)
            jk_counts[policy] = int(K)

        if isinstance(result.metadata, dict):
            components = result.metadata.setdefault("se_components", {})
            components.update(
                {
                    "includes_oracle_uncertainty": any_applied,
                    "oracle_variance_per_policy": var_oracle_map,
                    "oracle_jackknife_counts": jk_counts,
                    "oracle_jackknife_status_per_policy": status_by_policy,
                    "oracle_uncertainty_skipped_per_policy": skipped_by_policy,
                }
            )
            if skipped_by_policy and len(skipped_by_policy) == len(
                self.target_policies
            ):
                unique_statuses = set(status_by_policy.values())
                if unique_statuses == {"skipped_direct_oracle"}:
                    components["oracle_uncertainty_skipped"] = (
                        "100% evaluation oracle coverage"
                    )
                elif "unavailable" in unique_statuses:
                    components["oracle_uncertainty_skipped"] = (
                        "oracle jackknife unavailable"
                    )

    def _compute_correction_checks(self) -> Dict[str, Dict[str, Any]]:
        """Correction design check for every augmented policy.

        Computed once from the full-data evaluation table (never per
        bootstrap replicate). A passing check lets the residual-corrected
        level escape calibration-map gates (``level_gate_scope``); a failing
        check keeps the map's gates and, for the failures in
        ``correction_caution``, logs one WARNING (not inside planning's
        measurement loop, ``_quiet_correction_caution``).
        """
        checks: Dict[str, Dict[str, Any]] = {}
        if self._last_point is None or self._eval_table is None:
            return checks
        constant_flags = list(
            self._last_point.diagnostics.get("labelled_outcomes_constant", [])
        )
        for index, policy in enumerate(self.target_policies):
            if self._route_for_policy(policy) != "augmented":
                continue
            rows = self._eval_table.policy_indices == index
            propensities = None
            if (
                self.label_design.kind == "known_propensity"
                and self.label_design.propensities is not None
            ):
                propensities = np.asarray(
                    self.label_design.propensities[policy], dtype=float
                )
            try:
                check = correction_design_check(
                    self._eval_table.judge_scores[rows],
                    self._eval_table.oracle_mask[rows],
                    self._eval_table.prompt_ids[rows],
                    self.label_design.kind,
                    propensities=propensities,
                    labelled_outcomes_constant=(
                        bool(constant_flags[index])
                        if index < len(constant_flags)
                        else False
                    ),
                )
            except ValueError as error:
                # No check recorded: the policy keeps the gates.
                logger.debug(
                    f"Correction design check unavailable for policy "
                    f"'{policy}': {error}"
                )
                continue
            checks[policy] = check
            caution = correction_caution(policy, check)
            if caution and not _correction_caution_quiet():
                logger.warning(caution)
        return checks

    def _boundary_note(self, policy: str, card: Dict[str, Any]) -> str:
        checks: Dict[str, Dict[str, Any]] = getattr(self, "_correction_checks", {})
        return corrected_gate_note(
            f"boundary REFUSE-LEVEL ({card.get('out_of_range', 0.0):.1%} of judge "
            "scores outside the oracle calibration range)",
            checks.get(policy),
        )

    def _compute_policy_boundary_card(self, policy: str) -> Optional[Dict[str, Any]]:
        """Coverage badge (paper REFUSE-LEVEL gate) for one policy.

        Compares the policy's fresh-draw judge scores against the oracle
        calibration S-range the reward calibrator stored at fit time;
        >= 5% out-of-range mass refuses level claims (threshold canonical
        in gates.py). The shared helper emits the REFUSE-LEVEL warning when
        the badge gates this policy's level (``level_gate_scope``).
        """
        if self.reward_calibrator is None:
            return None
        pdata = self._policy_data.get(policy)
        if pdata is None:
            return None

        try:
            from ..diagnostics.reward_boundary import boundary_card_dict

            return boundary_card_dict(
                self.reward_calibrator,
                S_policy=pdata.judge_scores,
                R_policy=pdata.calibrated_rewards,
                warn_label=policy,
                emit_warning=self._level_gate_scope(policy, "REFUSE-LEVEL")[0],
            )
        except Exception as e:
            logger.debug(f"Could not compute boundary card for policy '{policy}': {e}")
            return None

    def _build_diagnostics(
        self,
        estimates: List[float],
        standard_errors: List[float],
        n_samples_used: Dict[str, int],
    ) -> DirectDiagnostics:
        """Build Direct-mode diagnostics.

        No weight metrics (ESS, tail indices) since we don't use weights.
        The identification risk that matters here is coverage: each
        policy's boundary card (the paper's coverage badge) is computed
        against the calibrator's oracle S-range, and a REFUSE-LEVEL badge
        sets CRITICAL when the policy's level depends on the calibrator
        (level_gate_scope; the shared boundary helper emits the loud
        warning). Complete-oracle policies, and residual-corrected policies
        whose correction design check passes, keep the card as a record of
        the map without a status.
        """
        policies = list(self.target_policies)

        # Build estimate dicts
        estimates_dict = {
            p: float(e) for p, e in zip(policies, estimates) if not np.isnan(e)
        }
        se_dict = {
            p: float(se) for p, se in zip(policies, standard_errors) if not np.isnan(se)
        }

        # Get calibration info (if calibrator was provided).
        # JudgeCalibrator implements get_calibration_info() since 0.4.0;
        # before that this guard never fired and the calibration fields
        # below were always None.
        cal_info = {}
        if self.reward_calibrator and hasattr(
            self.reward_calibrator, "get_calibration_info"
        ):
            cal_info = self.reward_calibrator.get_calibration_info()

        # Count total samples from fresh draws
        total_samples = sum(
            len(self._fresh_draws[p].samples)
            for p in self.target_policies
            if p in self._fresh_draws
        )
        valid_samples = sum(n_samples_used.values())

        # Coverage badges (paper REFUSE-LEVEL gate): judge-score mass
        # outside the oracle calibration range refuses level claims
        # (CRITICAL); a CAUTION card (boundary saturation) yields WARNING.
        # The card-status -> Status ladder is canonical in gates.py.
        boundary_cards: Dict[str, Dict[str, Any]] = {}
        status_per_policy: Dict[str, Status] = {p: Status.GOOD for p in policies}
        self._correction_checks: Dict[str, Dict[str, Any]] = (
            self._compute_correction_checks()
        )
        for policy, check in self._correction_checks.items():
            # Labels that contradict the declared design: never GOOD.
            if correction_caution(policy, check) is not None:
                status_per_policy[policy] = Status.WARNING
        for policy in policies:
            card = self._compute_policy_boundary_card(policy)
            if card is None:
                continue
            card = dict(card)
            applies_to_current_estimate, scope = self._level_gate_scope(
                policy, str(card.get("status"))
            )
            card["applies_to_current_estimate"] = applies_to_current_estimate
            if scope == "residual_corrected":
                card["gate_exemption"] = scope
                if card.get("status") == "REFUSE-LEVEL":
                    logger.info(self._boundary_note(policy, card))
            boundary_cards[policy] = card
            if not applies_to_current_estimate:
                continue
            card_status = BOUNDARY_CARD_STATUS_TO_STATUS.get(
                str(card.get("status")), Status.GOOD
            )
            status_per_policy[policy] = worst_status(
                status_per_policy[policy], card_status
            )

        # Labels too few or too alike to support the interval are never "good".
        for policy in self._label_caveats():
            status_per_policy[policy] = worst_status(
                status_per_policy[policy], Status.WARNING
            )

        diagnostics = DirectDiagnostics(
            estimator_type="Direct",
            method=self._method_name,
            n_samples_total=total_samples,
            n_samples_valid=valid_samples,
            policies=policies,
            estimates=estimates_dict,
            standard_errors=se_dict,
            n_samples_used=n_samples_used,
            status_per_policy=status_per_policy,
            boundary_cards=boundary_cards if boundary_cards else None,
            # Calibration metrics (fit-time, if a calibrator was provided)
            calibration_rmse=cal_info.get("oof_rmse", cal_info.get("rmse")),
            calibration_coverage=cal_info.get(
                "oof_coverage_at_01", cal_info.get("coverage_at_01")
            ),
            calibration_tolerance=(
                0.1
                if cal_info.get("oof_coverage_at_01", cal_info.get("coverage_at_01"))
                is not None
                else None
            ),
            n_oracle_labels=cal_info.get("n_oracle_labels"),
        )

        return diagnostics

    def _attach_reliability_metadata(
        self, metadata: Dict[str, Any], diagnostics: DirectDiagnostics
    ) -> None:
        """Record boundary cards and reliability gates in result metadata.

        The CLI's best-policy announcement reads
        ``metadata["reliability_gates"][policy]["flagged"]``: a REFUSE-LEVEL
        coverage badge qualifies the policy's point-winner announcement when
        the policy's level depends on the calibrator. Augmented policies'
        correction design checks go to ``metadata["correction_checks"]``; an
        exempt REFUSE-LEVEL badge leaves an unflagged gate with
        ``exemption`` and a note.
        """
        checks: Dict[str, Dict[str, Any]] = dict(
            getattr(self, "_correction_checks", {}) or {}
        )
        if checks:
            metadata["correction_checks"] = checks
        if not diagnostics.boundary_cards:
            return
        metadata["boundary_cards"] = diagnostics.boundary_cards
        gates: Dict[str, Dict[str, Any]] = {}
        for policy, card in diagnostics.boundary_cards.items():
            applies_to_current_estimate = bool(
                card.get("applies_to_current_estimate", True)
            )
            refuse_level = (
                card.get("status") == "REFUSE-LEVEL" and applies_to_current_estimate
            )
            reasons = []
            if refuse_level:
                reasons.append(
                    f"boundary: {card.get('out_of_range', 0.0):.1%} of judge "
                    f"scores outside the oracle calibration range"
                )
            gate: Dict[str, Any] = {
                "flagged": refuse_level,
                "refused": False,  # estimates are still reported
                "refuse_level_claims": refuse_level,
                "reasons": reasons,
            }
            if (
                card.get("status") == "REFUSE-LEVEL"
                and card.get("gate_exemption") == "residual_corrected"
            ):
                gate["exemption"] = "residual_corrected"
                gate["notes"] = [self._boundary_note(policy, card)]
            gates[policy] = gate
        metadata["reliability_gates"] = gates

    def _oracle_jackknife_matrix(self) -> Optional[np.ndarray]:
        """Recompute the reported point functional under each fold model."""
        cached = getattr(self, "_oracle_jackknife_matrix_cache", None)
        if isinstance(cached, np.ndarray):
            return cached
        self._oracle_jackknife_unavailable_reason = "unknown"
        if not self._fitted or self.reward_calibrator is None:
            self._oracle_jackknife_unavailable_reason = "calibrator_unavailable"
            return None
        if self._eval_table is None:
            self._oracle_jackknife_unavailable_reason = "evaluation_table_unavailable"
            return None
        if not hasattr(
            self.reward_calibrator, "get_fold_models_for_oua"
        ) or not hasattr(self.reward_calibrator, "predict_oof"):
            self._oracle_jackknife_unavailable_reason = (
                "calibrator_does_not_expose_cross_fitted_models"
            )
            return None

        fold_models = self.reward_calibrator.get_fold_models_for_oua()
        n_folds = sum(model is not None for model in fold_models.values())
        if n_folds < 2:
            self._oracle_jackknife_unavailable_reason = (
                "fewer_than_two_fitted_calibration_fold_models"
            )
            return None

        table = self._eval_table
        try:
            matrix = direct_oracle_jackknife_estimates(
                self.reward_calibrator,
                table,
                self.label_design,
                use_augmented_estimator=self._effective_augmentation(),
                correction_weight=self.correction_weight,
            )
        except Exception as exc:
            self._oracle_jackknife_unavailable_reason = (
                f"point_functional_recomputation_failed: {exc}"
            )
            logger.warning(
                "Calibration-aware oracle jackknife could not recompute the "
                "point functional: %s",
                exc,
            )
            return None

        if matrix is None:
            self._oracle_jackknife_unavailable_reason = (
                "fewer_than_two_fitted_calibration_fold_models"
            )
            return None
        if matrix.shape != (n_folds, len(self.target_policies)) or not np.all(
            np.isfinite(matrix)
        ):
            self._oracle_jackknife_unavailable_reason = (
                "non_finite_or_misaligned_jackknife_estimates"
            )
            return None
        self._oracle_jackknife_matrix_cache = matrix
        self._oracle_jackknife_unavailable_reason = "available"
        return matrix

    def get_oracle_jackknife(self, policy: str) -> Optional[np.ndarray]:
        """Return leave-fold estimates of this policy's reported functional."""
        if policy not in self.target_policies or policy not in self._policy_data:
            self._oracle_jackknife_unavailable_reason = "policy_unavailable"
            return None
        matrix = self._oracle_jackknife_matrix()
        if matrix is None:
            return None
        return matrix[:, self.target_policies.index(policy)].copy()

    def _store_df_info(
        self, result: EstimationResult, sampling_ses: List[float]
    ) -> None:
        """Store degrees of freedom information for t-based CI computation.

        This method stores DF information that EstimationResult.confidence_interval()
        will use to automatically compute t-based CIs.

        Cluster-only intervals use the cluster degrees of freedom (typically
        ``n_clusters - 1``). When oracle-jackknife variance is present, the
        two components use an approximate Welch--Satterthwaite effective df.
        Augmented policies under representative labels instead take
        ``n_L - q`` degrees of freedom from their labelled clusters, capped
        by the Welch df of ``(n_L - q, K - 1)`` and by the unadjusted Welch
        df of ``(G - 1, K - 1)`` (``df_method`` ``"labelled_clusters"``;
        issue #60).

        Args:
            result: EstimationResult with estimates and standard_errors already populated
                   (including oracle-jackknife adjustment if applicable)
            sampling_ses: Per-policy standard errors before adding oracle-
                jackknife variance.

        Side effects:
            - Stores DF info in result.metadata["degrees_of_freedom"]
        """
        from scipy import stats

        if not hasattr(self, "_df_cluster"):
            # No DF tracking (shouldn't happen but be defensive)
            logger.debug("No DF tracking available, skipping DF storage")
            return

        df_info = {}
        components = (
            result.metadata.get("se_components", {})
            if isinstance(result.metadata, dict)
            else {}
        )
        jk_counts = components.get("oracle_jackknife_counts", {})
        jk_statuses = components.get("oracle_jackknife_status_per_policy", {})
        oracle_variances = components.get("oracle_variance_per_policy", {})

        for i, policy in enumerate(self.target_policies):
            labelled = self._labelled_inference.get(policy)
            if np.isnan(result.estimates[i]) or np.isnan(result.standard_errors[i]):
                df_info[policy] = {
                    "available": False,
                    "df": None,
                    "reason": "standard_error_unavailable",
                    "se_method": self._se_methods.get(policy, "unavailable"),
                    "n_clusters": self._n_clusters.get(policy, 0),
                    "oracle_jackknife_status": jk_statuses.get(policy, "not_requested"),
                    "oracle_jackknife_folds": int(jk_counts.get(policy, 0)),
                }
                if labelled is not None and labelled["df"] is None:
                    df_info[policy].update(
                        {
                            "reason": "too_few_labelled_clusters",
                            "n_labelled_clusters": int(labelled["n_labelled_clusters"]),
                            "fitted_parameters": int(labelled["fitted_parameters"]),
                        }
                    )
                continue

            # Get cluster DF
            df_cluster = self._df_cluster.get(policy, len(result.estimates) - 1)

            # Combine the actual sampling and oracle components. Passing
            # dummy zero variances here would silently reinstate a fold-count
            # cap irrespective of the oracle component's variance share.
            status = str(jk_statuses.get(policy, "not_requested"))
            K = int(jk_counts.get(policy, 0)) if status == "applied" else 0
            se_sampling = (
                float(sampling_ses[i]) if i < len(sampling_ses) else float("nan")
            )
            var_oracle = (
                float(oracle_variances.get(policy, 0.0)) if status == "applied" else 0.0
            )
            if labelled is not None and labelled["df"] is None:
                labelled = None  # defensive: such a policy's SE is NaN (above)
            df_cap_applied = False
            if labelled is not None:
                # Issue #60: labelled-cluster df, never above the Welch df of
                # the (inflated) sampling and oracle components, nor above the
                # unadjusted interval's df (so the interval never narrows).
                df_final, df_cap_applied = labelled_cluster_df(
                    se_sampling,
                    labelled["df"],
                    var_oracle,
                    K,
                    se_unadjusted=float(
                        np.sqrt(labelled["v_labelled"] + labelled["v_unlabelled"])
                    ),
                    df_unadjusted=labelled["df_unadjusted"],
                )
                df_method = "labelled_clusters"
            else:
                _, df_final = combine_cluster_and_oracle(
                    se_sampling, df_cluster, var_oracle, K
                )
                df_method = "welch_satterthwaite" if var_oracle > 0.0 else "cluster"

            # Compute t-critical value for logging
            t_crit = stats.t.ppf(1 - 0.05 / 2, df_final)

            df_info[policy] = {
                "available": True,
                "df": float(df_final),
                "df_method": df_method,
                "t_critical": float(t_crit),
                "se_method": self._se_methods.get(policy, "standard"),
                "n_clusters": self._n_clusters.get(policy, len(result.estimates)),
                "oracle_jackknife_status": status,
                "oracle_jackknife_folds": K,
            }
            if labelled is not None:
                df_info[policy].update(
                    {
                        "n_labelled_clusters": int(labelled["n_labelled_clusters"]),
                        "fitted_parameters": int(labelled["fitted_parameters"]),
                        "labelled_variance_inflation": float(
                            labelled["variance_inflation"]
                        ),
                        "labelled_variance_share": float(
                            labelled["labelled_variance_share"]
                        ),
                        "labels_coupled": bool(labelled["labels_coupled"]),
                        "labels_coupled_fraction": float(
                            labelled["labels_coupled_fraction"]
                        ),
                        "oracle_df_cap_applied": bool(df_cap_applied),
                    }
                )

            logger.debug(
                f"Stored DF info for {policy}: df={df_final}, t_crit={t_crit:.3f}, "
                f"method={self._se_methods.get(policy, 'standard')}"
            )

        # Store in metadata (serialized mirror) and as the typed CI record
        if not isinstance(result.metadata, dict):
            result.metadata = {}
        result.metadata["degrees_of_freedom"] = df_info
        result.ci_info = CIInfo(
            method="t",
            alpha=0.05,
            lower=None,
            upper=None,
            df_per_policy=df_info,
        )

    def _store_pairwise_inference(
        self, result: EstimationResult, sampling_ses: List[float]
    ) -> None:
        """Store per-pair difference inference for the analytic path.

        Writes ``result.metadata["pairwise_inference"]`` with one entry per
        (i < j) policy pair, keyed ``"i-j"`` in estimate order, that
        ``EstimationResult.compare_policies`` consumes as its
        "paired_if_oua" basis. Each entry combines:

        - a sampling SE with an explicit pairing ``basis``:
          "index_paired" (identical ordered prompt_id lists — per-row IF
          differences, the pre-0.5.1 SE now justified by verified row
          alignment), "prompt_paired" (same prompts as multisets but
          different order — IFs aggregated per prompt_id, paired per
          prompt), or "independent" (partial/no prompt overlap —
          independent combination of the per-policy sampling SEs);
        - the oracle-jackknife variance of the DIFFERENCE,
          Var_jk(jack_i - jack_j), from the cached per-policy
          leave-one-fold estimate vectors (shared fold order across
          policies), so shared-calibrator error cancels where it should
          (F̂_i ≈ F̂_j on near-tie pairs makes this term ≈ 0 — the
          analytic near-tie no-op is correct, unlike the bootstrap path's
          residual-correction noise);

        as se = sqrt(se_sampling² + var_oua_diff), with an approximate
        Welch--Satterthwaite effective df via combine_cluster_and_oracle.
        Pairs involving a policy with a labelled-cluster interval use that
        rule instead (see ``_pairwise_entry``).

        Args:
            result: Assembled result (post-OUA standard errors).
            sampling_ses: PRE-OUA per-policy sampling SEs in
                target_policies order (the OUA component enters per pair
                via the jackknife difference variance, never double-counted
                from the per-policy SEs).
        """
        policies = self.target_policies
        if len(policies) < 2:
            return

        # Per-policy jackknife vectors (None disables the pair's OUA term),
        # mirroring the OUA skip conditions in _apply_oua_jackknife.
        jack_by_policy: Dict[str, Optional[np.ndarray]] = {p: None for p in policies}
        if self.oua_jackknife and self.reward_calibrator is not None:
            for policy in policies:
                try:
                    jack_by_policy[policy] = self.get_oracle_jackknife(policy)
                except Exception as e:
                    logger.debug(
                        f"Pairwise OUA: oracle jackknife failed for " f"'{policy}': {e}"
                    )

        pairwise: Dict[str, Dict[str, Any]] = {}
        for i in range(len(policies)):
            for j in range(i + 1, len(policies)):
                try:
                    entry = self._pairwise_entry(
                        result, i, j, sampling_ses, jack_by_policy
                    )
                except Exception as e:
                    logger.debug(f"Pairwise inference failed for pair {i}-{j}: {e}")
                    entry = None
                if entry is not None:
                    pairwise[f"{i}-{j}"] = entry

        if pairwise and isinstance(result.metadata, dict):
            result.metadata["pairwise_inference"] = pairwise

    def _pairwise_entry(
        self,
        result: EstimationResult,
        i: int,
        j: int,
        sampling_ses: List[float],
        jack_by_policy: Dict[str, Optional[np.ndarray]],
    ) -> Optional[Dict[str, Any]]:
        """Build one JSON-safe metadata["pairwise_inference"] entry.

        Returns None when the pair cannot support difference inference
        (NaN estimates, missing data, or a degenerate SE) — the pair is
        then simply absent and compare_policies falls through to its
        legacy basis.

        When either policy takes its df from labelled clusters (augmented,
        representative labels; issue #60), the pair does too. The paired
        sampling variance is split into prompts labelled for any such policy
        and the rest; the labelled part is inflated by the largest of their
        ``n_L / (n_L - q)`` factors and the df is the smallest of their
        ``n_L - q``, capped by the Welch df with the oracle term and by the
        unadjusted pair's Welch df (so the pair's interval never narrows).
        Both choices are conservative when the label sets differ in size.
        """
        policies = self.target_policies
        p1, p2 = policies[i], policies[j]
        if i >= len(result.estimates) or j >= len(result.estimates):
            return None
        if np.isnan(result.estimates[i]) or np.isnan(result.estimates[j]):
            return None
        pd1 = self._policy_data.get(p1)
        pd2 = self._policy_data.get(p2)
        if pd1 is None or pd2 is None:
            return None
        labelled = [
            self._labelled_inference[policy]
            for policy in (p1, p2)
            if policy in self._labelled_inference
        ]
        if any(info["df"] is None for info in labelled):
            # No interval for that policy, so none for the pair;
            # compare_policies refuses it via inference_unavailable_policies.
            return None
        labelled_summary: Dict[str, Any] = {}
        # The pair's SE and df before the labelled-cluster adjustment; they
        # cap its df so the pair's interval never narrows.
        se_unadjusted = float("nan")
        df_unadjusted = 1

        # A policy with a single evaluation cluster has no estimable sampling
        # variance: its centered cluster contributions are identically zero,
        # so a stored pair SE would silently reflect only the other policy
        # (anti-conservative). Mirror the bootstrap path and leave the pair
        # unavailable — the inference_unavailable_policies guard in
        # compare_policies then refuses the comparison.
        if len(set(pd1.prompt_ids)) < 2 or len(set(pd2.prompt_ids)) < 2:
            return None
        if {p1, p2} & set(self._mirrored_policies()):
            return None

        if not self.paired_comparison:
            if i >= len(sampling_ses) or j >= len(sampling_ses):
                return None
            se_sampling = float(
                np.sqrt(float(sampling_ses[i]) ** 2 + float(sampling_ses[j]) ** 2)
            )
            df_pairs = min(
                int(getattr(self, "_df_cluster", {}).get(p1, 1)),
                int(getattr(self, "_df_cluster", {}).get(p2, 1)),
            )
            basis = "independent_requested"
            n_pairs = 0
            if labelled:
                # The per-policy sampling SEs are already inflated; their
                # labelled share is reported before inflation. Unpaired
                # policies' clusters are distinct units, so the labelled
                # clusters add up.
                raw_variance = 0.0
                for index, policy in ((i, p1), (j, p2)):
                    info = self._labelled_inference.get(policy)
                    raw_variance += (
                        info["v_labelled"] + info["v_unlabelled"]
                        if info is not None
                        else float(sampling_ses[index]) ** 2
                    )
                labelled_variance = sum(info["v_labelled"] for info in labelled)
                se_unadjusted = float(np.sqrt(raw_variance))
                df_unadjusted = min(
                    (
                        int(self._labelled_inference[policy]["df_unadjusted"])
                        if policy in self._labelled_inference
                        else int(getattr(self, "_df_cluster", {}).get(policy, 1))
                    )
                    for policy in (p1, p2)
                )
                labelled_summary = {
                    "n_labelled_clusters": sum(
                        int(info["n_labelled_clusters"]) for info in labelled
                    ),
                    "labelled_variance_inflation": max(
                        float(info["variance_inflation"]) for info in labelled
                    ),
                    "labelled_variance_share": (
                        float(labelled_variance / raw_variance)
                        if raw_variance > 0
                        else float("nan")
                    ),
                }
        else:
            if not result.influence_functions:
                return None
            if1 = np.asarray(result.influence_functions.get(p1), dtype=float)
            if2 = np.asarray(result.influence_functions.get(p2), dtype=float)
            if if1.shape != (len(pd1.prompt_ids),) or if2.shape != (
                len(pd2.prompt_ids),
            ):
                return None

            # Cluster contributions to each policy mean. Taking their
            # difference over the prompt union handles repeated draws and
            # partial overlap while retaining requested prompt covariance.
            contributions1: Dict[str, float] = {}
            contributions2: Dict[str, float] = {}
            for value, prompt_id in zip(if1, pd1.prompt_ids):
                contributions1[prompt_id] = contributions1.get(prompt_id, 0.0) + float(
                    value
                ) / len(if1)
            for value, prompt_id in zip(if2, pd2.prompt_ids):
                contributions2[prompt_id] = contributions2.get(prompt_id, 0.0) + float(
                    value
                ) / len(if2)
            union_prompts = sorted(set(contributions1) | set(contributions2))
            G = len(union_prompts)
            if G < 2:
                return None
            cluster_differences = np.asarray(
                [
                    contributions1.get(prompt_id, 0.0)
                    - contributions2.get(prompt_id, 0.0)
                    for prompt_id in union_prompts
                ],
                dtype=float,
            )
            cluster_differences -= np.mean(cluster_differences)
            se_sampling = float(np.sqrt((G / (G - 1)) * np.sum(cluster_differences**2)))
            df_pairs = G - 1
            if labelled:
                labelled_prompts = set().union(
                    *(info["labelled_prompts"] for info in labelled)
                )
                is_labelled = np.asarray(
                    [prompt_id in labelled_prompts for prompt_id in union_prompts],
                    dtype=bool,
                )
                v_labelled = float(
                    (G / (G - 1)) * np.sum(cluster_differences[is_labelled] ** 2)
                )
                v_unlabelled = float(
                    (G / (G - 1)) * np.sum(cluster_differences[~is_labelled] ** 2)
                )
                inflation = max(float(info["variance_inflation"]) for info in labelled)
                se_sampling = float(np.sqrt(inflation * v_labelled + v_unlabelled))
                df_pairs = min(int(info["df"]) for info in labelled)
                raw_variance = v_labelled + v_unlabelled
                se_unadjusted = float(np.sqrt(raw_variance))
                df_unadjusted = G - 1
                labelled_summary = {
                    "n_labelled_clusters": int(np.sum(is_labelled)),
                    "labelled_variance_inflation": inflation,
                    "labelled_variance_share": (
                        float(v_labelled / raw_variance)
                        if raw_variance > 0
                        else float("nan")
                    ),
                }
            overlap = set(contributions1) & set(contributions2)
            if len(overlap) == G:
                basis = "prompt_cluster_paired"
                n_pairs = G
            elif overlap:
                basis = "prompt_cluster_partial_overlap"
                n_pairs = len(overlap)
            else:
                basis = "prompt_cluster_disjoint"
                n_pairs = 0

        # Oracle-uncertainty component: jackknife variance of the
        # DIFFERENCE of the per-policy leave-one-fold estimate vectors
        # (fold order is shared — both come from the same calibrator's
        # fold models via get_oracle_jackknife)
        jack1 = jack_by_policy.get(p1)
        jack2 = jack_by_policy.get(p2)
        var_oua_diff = 0.0
        n_folds = 0
        if (
            jack1 is not None
            and jack2 is not None
            and len(jack1) == len(jack2)
            and len(jack1) >= 2
        ):
            var_oua_diff = float(
                oracle_jackknife_variance(
                    np.asarray(jack1, dtype=float) - np.asarray(jack2, dtype=float)
                )
            )
            n_folds = len(jack1)
        if (
            self._route_for_policy(p1) == "direct_oracle"
            and self._route_for_policy(p2) == "direct_oracle"
        ):
            n_folds = 0
            var_oua_diff = 0.0

        se_total, df_final = combine_cluster_and_oracle(
            se_sampling, df_pairs, var_oua_diff, n_folds
        )
        if not np.isfinite(se_total) or se_total <= 0:
            return None
        df_method = "welch_satterthwaite" if var_oua_diff > 0.0 else "cluster"
        df_cap_applied = False
        if labelled:
            df_final, df_cap_applied = labelled_cluster_df(
                se_sampling,
                df_pairs,
                var_oua_diff,
                n_folds,
                se_unadjusted=se_unadjusted,
                df_unadjusted=df_unadjusted,
            )
            df_method = "labelled_clusters"

        entry: Dict[str, Any] = {
            "policy1": p1,
            "policy2": p2,
            "se": float(se_total),
            "df": float(df_final),
            "df_method": df_method,
            "basis": basis,
            "se_sampling": float(se_sampling),
            "var_oua_diff": float(var_oua_diff),
            "n_pairs": int(n_pairs),
            "oua_folds": int(n_folds),
        }
        if labelled:
            entry.update(labelled_summary)
            entry["oracle_df_cap_applied"] = bool(df_cap_applied)
        return entry

    @staticmethod
    def _per_prompt_means(
        values: np.ndarray, prompt_ids: List[str]
    ) -> Dict[str, float]:
        """Mean of `values` per prompt_id (for prompt-paired difference SEs)."""
        sums: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        for value, pid in zip(values, prompt_ids):
            sums[pid] = sums.get(pid, 0.0) + float(value)
            counts[pid] = counts.get(pid, 0) + 1
        return {pid: sums[pid] / counts[pid] for pid in sums}

    def _estimate_with_bootstrap(self, bootstrap_reason: str) -> EstimationResult:
        """Compute estimates using cluster bootstrap with calibrator refit.

        This method is used when bootstrap inference is preferred over
        analytic cluster-robust SEs. It jointly resamples:
        1. Prompt sampling variance
        2. Calibrator uncertainty
        3. Calibration/evaluation dependence

        The analytic default instead uses the additive cluster-robust +
        oracle-jackknife decomposition validated on the paper's shared-prompt
        Arena grid and records any frame overlap in result metadata.

        Args:
            bootstrap_reason: Reason why bootstrap was selected (for metadata)

        Returns:
            EstimationResult with bootstrap-based confidence intervals
        """
        from ..diagnostics.robust_inference import (
            cluster_bootstrap_direct_with_refit,
            make_calibrator_factory,
        )

        logger.info(f"Using cluster bootstrap inference ({bootstrap_reason})")

        # Build evaluation table from fresh draws
        eval_table = self._build_eval_table(
            couple_policy_prompts=self.paired_comparison
        )

        point = self._compute_point_estimate()

        # Preserve auto mode when it was requested: mode selection is part of
        # the estimator and is rerun in every weighted bootstrap world.
        from typing import Literal, cast

        if self.reward_calibrator is not None:
            if self._provenance_explicit:
                mode_str = getattr(
                    self.reward_calibrator, "calibration_mode", "monotone"
                )
            else:
                mode_str = getattr(
                    self.reward_calibrator, "selected_mode", None
                ) or getattr(self.reward_calibrator, "calibration_mode", "monotone")
                if mode_str == "monotone" and getattr(
                    self.reward_calibrator, "covariate_names", None
                ):
                    # Too few labelled rows made a covariate fit fall back to
                    # monotone; a monotone refit cannot take covariates, so
                    # refit as two-stage (as calibrated_mean_ci does) and let
                    # each replicate fall back too.
                    mode_str = "two_stage"
            if mode_str not in ("monotone", "two_stage", "auto"):
                mode_str = "monotone"
        else:
            mode_str = "monotone"

        selected_mode = cast(Literal["monotone", "two_stage", "auto"], mode_str)

        # Create calibrator factory with fixed mode
        calibrator_factory = make_calibrator_factory(
            mode=selected_mode,
            covariate_names=(
                self.reward_calibrator.covariate_names
                if self.reward_calibrator
                and hasattr(self.reward_calibrator, "covariate_names")
                else None
            ),
            seed=self.bootstrap_seed,
        )

        # Positive weights retain every calibration cluster, so there is no
        # minimum-label rejection threshold and exactly B worlds are run.
        bootstrap_result = cluster_bootstrap_direct_with_refit(
            eval_table=eval_table,
            calibrator_factory=calibrator_factory,
            n_bootstrap=self.n_bootstrap,
            alpha=0.05,
            seed=self.bootstrap_seed,
            use_augmented_estimator=self._effective_augmentation(),
            calibration_provenance=self.calibration_provenance,
            label_design=self.label_design,
            point_calibrator=self.reward_calibrator,
            correction_weight=self.correction_weight,
        )

        # Rows that cancel within every prompt say nothing about the policy.
        unavailable_reasons = {
            policy: "one_cluster"
            for policy in bootstrap_result["inference_unavailable_policies"]
        }
        for policy in self._mirrored_policies():
            index = self.target_policies.index(policy)
            unavailable_reasons.setdefault(policy, "mirrored_pairs")
            for key in ("standard_errors", "ci_lower", "ci_upper"):
                bootstrap_result[key][index] = np.nan
            bootstrap_result["bootstrap_matrix"][:, index] = np.nan

        # ESTIMATOR CONSISTENCY: Use bootstrap's theta_hat as reported estimate.
        # The bootstrap refits calibrator on fresh draws oracle, so we must use its
        # point estimates for consistency. Using self._policy_data (logged-data calibrator)
        # would create an estimator mismatch (expected with small oracle samples).
        estimates = bootstrap_result["estimates"]
        if not np.allclose(estimates, point.estimates, equal_nan=True):
            raise RuntimeError(
                "Internal estimator mismatch: analytic and bootstrap point "
                "implementations returned different values"
            )

        # Use bootstrap SEs (these correctly capture calibrator uncertainty)
        standard_errors = bootstrap_result["standard_errors"]

        # Build n_samples_used
        n_samples_used = {}
        for i, policy in enumerate(self.target_policies):
            if policy in self._fresh_draws:
                n_samples_used[policy] = len(self._fresh_draws[policy].samples)
            else:
                n_samples_used[policy] = 0

        # Build influence functions (for compatibility)
        influence_functions = {}
        for policy in self.target_policies:
            if policy in self._policy_data:
                pdata = self._policy_data[policy]
                policy_idx = self.target_policies.index(policy)
                if not np.isnan(estimates[policy_idx]):
                    influence_functions[policy] = (
                        point.pseudo_outcomes[policy_idx] - estimates[policy_idx]
                    )

        # Bootstrap-specific metadata
        coupled, overlap = self._calibration_overlaps_evaluation()
        extra_metadata: Dict[str, Any] = {
            "inference": {
                "method": "cluster_bootstrap_refit",
                "n_bootstrap_requested": self.n_bootstrap,
                "n_bootstrap_valid": bootstrap_result["n_valid_replicates"],
                "n_attempts": bootstrap_result["n_attempts"],
                "skip_rate": bootstrap_result["skip_rate"],
                "seed": self.bootstrap_seed,
                "n_clusters": bootstrap_result["n_clusters"],
                "cluster_id_field": "prompt_id",
                "coupled": coupled,
                "coupling_overlap": overlap,
                "bootstrap_refit_mode": selected_mode,
                "bootstrap_scheme": bootstrap_result["bootstrap_scheme"],
                "oracle_count_summary": bootstrap_result["oracle_count_summary"],
                "bootstrap_reason": bootstrap_reason,
                "label_design": self.label_design.kind,
                "effective_estimator_routes": point.diagnostics["routes"],
                "correction_weight_rule": self.correction_weight,
                "correction_weights": point.diagnostics.get("correction_weights"),
                "paired_comparison": self.paired_comparison,
                "prompt_weight_coupling": (
                    "shared_by_prompt"
                    if self.paired_comparison
                    else "independent_by_policy_prompt"
                ),
                "policy_cluster_counts": bootstrap_result["policy_cluster_counts"],
                "inference_unavailable_policies": bootstrap_result[
                    "inference_unavailable_policies"
                ],
                "inference_unavailable_reason": bootstrap_result[
                    "inference_unavailable_reason"
                ],
            },
            "bootstrap_ci": {
                "lower": [float(x) for x in bootstrap_result["ci_lower"]],
                "upper": [float(x) for x in bootstrap_result["ci_upper"]],
                "method": "percentile",
                "alpha": 0.05,
            },
            "se_components": {
                "includes_oracle_uncertainty": bool(
                    self.reward_calibrator is not None
                    and any(
                        route != "direct_oracle"
                        for route in point.diagnostics["routes"]
                    )
                ),
                "includes_mc_variance": False,
                "via_bootstrap": True,
                "calibration_variance_decomposition": {
                    "available": False,
                    "reason": (
                        "joint bootstrap does not separately identify calibration "
                        "variance"
                    ),
                },
            },
            "point_estimator": point.diagnostics,
            "calibration_provenance": bootstrap_result["provenance_summary"],
            "calibration_provenance_explicit": self._provenance_explicit,
            "inference_unavailable_policies": [
                policy
                for policy in self.target_policies
                if policy in unavailable_reasons
            ],
            "inference_unavailable_reasons": unavailable_reasons,
        }

        result = self._assemble_result(
            estimates=list(estimates),
            standard_errors=list(standard_errors),
            n_samples_used=n_samples_used,
            influence_functions=influence_functions,
            method=f"{self._method_name}_bootstrap",
            extra_metadata=extra_metadata,
        )

        # Attach the paired (B, P) replicate matrix — one joint cluster
        # resample + calibrator refit per row — so compare_policies can do
        # honest paired difference inference (its "paired_bootstrap" path).
        # Attach-only: the per-policy estimates/SEs/CIs above are untouched.
        # Columns follow eval_table.policy_names == self.target_policies
        # (the same ordering assumption the estimates above already rely on).
        bootstrap_matrix = np.asarray(bootstrap_result["bootstrap_matrix"], dtype=float)
        if bootstrap_matrix.ndim == 2 and bootstrap_matrix.shape[1] == len(
            self.target_policies
        ):
            result.bootstrap_samples = bootstrap_matrix

        # Log the exact percentile interval returned to users.
        for i, policy in enumerate(self.target_policies):
            if not np.isnan(estimates[i]):
                ci_lower = bootstrap_result["ci_lower"][i]
                ci_upper = bootstrap_result["ci_upper"][i]
                logger.info(
                    f"Bootstrap estimate for '{policy}': {estimates[i]:.4f} ± {standard_errors[i]:.4f} "
                    f"(95% percentile CI: [{ci_lower:.4f}, {ci_upper:.4f}])"
                )

        return result
