# Changelog

## [Unreleased]

### Changed

- With three or more policies, `summary()` and `cje analyze` print the
  Benjamini-Hochberg adjusted p-value as `p_adj` next to each pair's unadjusted
  one, instead of pointing to `compare_all_policies(adjust="bh")`. The
  adjustment covers every pair that can be tested, including pairs that are not
  printed. Estimates, intervals, `p_value`, `significant` and two-policy output
  are unchanged (#84).

## [0.12.0] - 2026-12-30

CJE no longer reports "good" when the labels cannot support it. Statuses,
warnings and some intervals change, blank ids now raise, and rare yes/no
outcomes get their own function. Apart from those cases, estimates and intervals
are the same as in 0.11.0.

### Added

- `stratified_rate_ci` estimates how often a rare yes/no outcome happens from
  reviews drawn at random within strata, such as flagged and unflagged
  transcripts. Its interval stays wide when no positive was found.
  `rate_difference_ci` compares two such rates. In simulations of a 2% rate
  with a scanner that catches 60%, its 95% intervals covered the truth 97% of
  the time, against 75% for `label_design="known_propensity"`.
  [Guide](guides/rare-outcomes.md)
- `analyze_dataset` and `calibrated_mean_ci` warn when a yes/no outcome was seen
  in fewer than five of the labelled prompts that matter most to the interval,
  and `summary()` says so. Before, 200 labels with no positive reported
  "0.000, 95% CI [0.000, 0.000]" with no caveat in the summary. The counts are
  in `metadata["point_estimator"]["rare_outcome_counts"]`, and such a policy's
  status is now at least `warning`.
- `metadata["correction_checks"][policy]` for every augmented policy, and
  `diagnostics["correction_check"]` in `calibrated_mean_ci`: `passed`, `failed`
  and the numbers behind them. `cje.diagnostics.gates` exposes
  `correction_design_check`, `level_gate_scope` and the thresholds
  `CORRECTION_EXEMPT_MIN_LABELLED_PROMPTS` (20) and
  `CORRECTION_DESIGN_BALANCE_T` (3.0).

### Changed

- **Identical labels no longer give a zero-width interval.** When 20 of 20
  labels passed, `analyze_dataset` and `calibrated_mean_ci` reported 100%, 95%
  CI [100%, 100%], `Status: good`. The interval is now what that many identical
  labels rule out ([88%, 100%] here, as in `stratified_rate_ci`), the status is
  `warning` and `summary()` says why. In simulations of a 98% pass rate with 20
  labels, the old interval had zero width in 62% of runs and covered the truth
  in 38%; the new one covered in all 400. The same holds for a policy that
  borrows its calibration from identical labels. If the label scale is neither
  declared nor within [0, 1], no interval is given, and `output_scale` with
  labels that are all one value now raises: declare `fresh_oracle_scale`.
  - Paired differences do not include this uncertainty. They are marked
    `[identical labels: ...]`, and `best_policy()` is no longer `decision_ready`
    when they decide it. Before, 5 of 5 passing beat 60 of 100 with p<0.001;
    `rate_difference_ci` puts that difference at 1 to 50 points.
  - Two policies whose paired difference never varies now show the comparison as
    unavailable, not as [0, 0].
- **A/B pairs entered in both orders are caught when the rows share a prompt id.**
  Entering each pair twice, as A vs B and as B vs A with the label flipped, makes
  the estimate 50% whatever the raters said, and it was reported as 50%, 95% CI
  [50%, 50%], `Status: good`. When the rows of (nearly) every labelled prompt
  cancel, there is now no interval, the status is `warning`, `summary()` says to
  enter each pair once, and comparisons with that policy raise
  `InferenceUnavailableError`, as they do for a policy with a single prompt. If
  the mirrored rows have separate ids, the interval stays, and `summary()` asks
  you to check only when every row has an exact mirror image and the judge gives
  at least ten distinct scores.
- **Blank ids are refused.** `calibrated_mean_ci`, `compare_judges` and
  `transport_audit` read `None`, `NaN` and empty `cluster_ids` as one cluster,
  and `analyze_dataset` did the same with a `NaN` or empty `prompt_id`. With half
  the ids blank, 95% intervals covered 88% of the time. The array functions now
  raise. In a record, a blank `prompt_id` counts as missing: the id comes from
  the `prompt` text. With neither, an evaluation record is invalid and a
  calibration record gets an id of its own. `cje validate` follows the same rule.
- **A policy corrected by its own labels is no longer graded on its calibration
  map.** The score-support badge (`CAUTION`, `REFUSE-LEVEL`) and a transport
  `FAIL` describe the map, and an `augmented` estimate does not rest on it. The
  badge also counted calibrated scores near 0 and 1, which is what a good judge
  of a yes/no outcome produces: in simulations with 100 labels, 79% of runs with
  a strong judge read `Status: warning`, against 27% with a medium one and 45%
  with pure noise, with the same interval coverage. Such a policy is now exempt
  when its labels pass a design check: at least 20 effective labelled prompts
  (and, under known propensities, a design effective sample size of at least
  20), labelled outcomes that are not all identical, no unlabelled row declared
  at propensity 1, and judge scores on the labelled rows that match the policy's
  under the declared design. A `REFUSE-LEVEL` or `FAIL` is lifted only if, in
  addition, fewer than 5% of the policy's scores lie beyond its own labelled
  ones. The badge and audit stay in the record, marked
  `applies_to_current_estimate: false` and
  `gate_exemption: "residual_corrected"`, and `summary()` notes a lifted
  `REFUSE-LEVEL` or `FAIL`. Policies that fail the check, and every other route,
  keep the gates as before. Saved results replay the gates they were saved with.
  Estimates and intervals do not change, but `best_policy()` can now name a
  policy that a gate used to demote.
- **Labels that contradict the declared design now show.** Label propensities
  the data rule out were accepted silently. In a simulation with uneven
  sampling, declaring 1.0 for every row gave 0.642 for a true 0.500, and 10% of
  95% intervals covered. When unlabelled rows are declared at propensity 1, the
  labelled rows do not look like the declared sample, or a few rare, heavily
  weighted rows leave a design effective sample size below 20, CJE logs a
  warning, prints a line in `summary()`, sets the policy's status to at least
  `warning`, and `best_policy()` is not `decision_ready` when that policy is in
  the comparison. `calibrated_mean_ci` logs the same warning. The check can only
  find fault: it catches labels strongly selected by judge score, but often
  misses a mild tilt and never sees selection unrelated to the score.
- When a leader keeps a failed gate, `best_policy().decision_note` says what its
  labels lack. It used to suggest re-running without the failed audit.
- The package links, PLAYBOOK, estimator README and demo notebook point to
  GitHub, arXiv and eddielandesberg.com. cimolabs.com has been retired and
  forwards there.

### Fixed

- `analyze_dataset` reads transport probe labels on `calibration_oracle_scale`
  when the evaluated responses have no labels and `fresh_oracle_scale` is not
  given. Before, with a calibration scale such as (1, 5) the audit raised, and on
  (0, 100) it could fail good data. Contributed by chenyangsu
  ([#95](https://github.com/cimo-labs/cje/pull/95)).

## [0.11.0] - 2026-11-24

Adds `compare_judges`. No existing default or output changes.

### Added

- **`compare_judges` compares several judges against one oracle on the same
  labelled rows (issue #71).** Each judge gets its own cross-fitted
  `JudgeCalibrator` on folds shared by every judge. `table` reports per judge
  the labelled rows and prompt clusters, the selected mode, out-of-fold RMSE,
  out-of-fold R² pooled and within policy, `Var(f)` and `Var(Y - f)`, and
  their prompt-clustered versions with the covariance term. `pairwise`
  reports each judge against a reference: the differences in within-policy
  R² and RMSE, the label multiplier (labelled rows the reference needs per
  labelled row of the judge, plentiful unlabelled rows), and, with
  `n_unlabeled`, the finite-N variance ratio and multiplier. The multipliers
  treat prompts, not rows, as independent: with one labelled row per prompt
  the plentiful-row multiplier is `(1 - R²_ref) / (1 - R²_J)`, and with
  several labelled draws per prompt it accounts for judge errors shared
  within a prompt (in simulations with four labelled draws per prompt the
  row-level ratio understated the reference's label need by 20% to about
  90%). The table's out-of-fold R² describes a calibrator fitted on about
  (K-1)/K of the labels, so it runs slightly low and its interval can
  under-cover the full-data value; the differences between judges and the
  multiplier are unaffected. With
  `n_unlabeled`, a warning fires when labelled rows per policy differ by more
  than 1.5 times, since the finite-N fields use their mean. Intervals come
  from a paired prompt-cluster bootstrap (positive Exp(1) weights shared by
  every judge) that refits each judge in every replicate. Representative
  labels only; judges keep their own score scales (`judge_scales` checks a
  declared range). Additive: no existing default or output changes. See
  `guides/comparing-judges.md`.

## [0.10.2] - 2026-11-24

Input fixes and documentation from a review of 0.10.0. Estimates change only
for a DataFrame `calibration_data` with blank identity cells, which now gives
the same results as the same records.

### Fixed

- **A DataFrame passed as `calibration_data` now reads like the same records.**
  Blank cells (NaN, None, pandas NA) were kept as values, so a table built
  from records with an optional `prompt_id` put every row without one into a
  single cluster named "nan". In one example the standard errors tripled
  (0.034 to 0.108) with identical estimates; with partial `row_id` or
  `response` columns the load raised or, with `on_invalid="drop"`, dropped
  most rows. Blank cells are now treated as absent fields, as in the records
  and the JSONL file.
- NumPy booleans (`np.True_`) as judge scores or oracle labels are rejected
  like Python booleans instead of being read as 1.0 and 0.0.
- `weighted_paired_audit` rejects text in `predictions` or `outcomes`
  (previously `"1"` was silently converted) and cluster ids that mix strings
  and integers, where `1` and `"1"` named different clusters.

### Documentation

- `weighted_paired_audit`: the interval's width is fixed by the design
  probabilities, target masses and declared bounds. A better predictor reduces
  the estimate's variance but never narrows the reported interval; with few
  reviews it falls back toward the identification bounds. The guide and
  docstring now say so (the docstring said "observed" bounds; they are the
  declared ones).
- The transport sensitivity shift (0.10.0) is in outcome-minus-prediction
  residual units: the estimate plus `point_shift` equals the margin. The agent
  skill now says the shift measures fragility only and is never a reason to
  name a winner or a lean (hard rule 5).

## [0.10.1] - 2026-11-22

- The bundled agent skill now routes binary review planning, finite-frame paired audits, historical fit weights, and transport sensitivity from its first page. The four-label calibration minimum applies to fitting a judge. A fully observed finite frame can be summarized directly.
- The installed reference includes offline examples and distinguishes fixed review quotas, historical selection probabilities, and target traffic masses. The README, playbook and agent installation instructions describe the same sampling designs.

## [0.10.0] - 2026-11-22

### Calibration data and interpretation

- `analyze_dataset(calibration_data=...)` accepts a separate sequence of records or a pandas DataFrame. It uses the same field, scale, identity, and overlap checks as an external JSONL file.
- For an exclusively external calibration fit, `calibration_weight_field` supplies positive relative fit weights for the labeled rows. Current audit-label inclusion probabilities and the target traffic mix have separate meanings.
- For paired calibrated contrasts that depend on unverified transport, `compare_policies` reports the signed change in differential calibration error needed to reach zero or a supplied `sensitivity_margin`. It reports a separate threshold for the conditional interval. Existing audit and decision gates still apply.

### Sampling and planning

- `weighted_paired_audit` estimates a prespecified bounded paired outcome on a known finite cluster frame sampled in two Bernoulli stages. It accepts known traffic and conditional human-review probabilities and optional fixed target masses. Its conservative fixed-look interval uses the sampling design and known outcome support. The result also reports the observed-label identification bounds, coverage of target mass, and effective counts. On a sparse WMT replay, sampling intervals averaged 48.9 percentage points wide.
- `plan_binary_reviews` allocates an equal-cost review budget across judge failures and passes. It sizes for a human outcome mean or binary calibration slope, accommodates available cluster counts, and can seek a target standard error.
- The two-stage calibrator now reuses the spline predictions within each training fold. A parity run across tied scores, numeric covariates, unequal weights, and small-fold fallbacks reproduced the original predictions exactly.

## [0.9.4] - 2026-11-02

A fix to auto calibration mode on tied judge scores, a corrected per-stratum
standard error in the docs, and two new examples. The API is unchanged from
0.9.3; estimates change only on data whose tied scores straddled the cuts
auto mode uses to compare fits (details below).

### Fixed

- **Auto calibration mode no longer depends on the order of tied judge
  scores.** Auto mode compares the monotone and two-stage fits in the low, mid
  and high thirds of the judge scores. The thirds were cut from an unstable
  sort, so when a block of tied scores straddled a cut, which of its rows fell
  on each side, and sometimes the selected mode, depended on the row order and
  the platform's sort. On the shipped Arena sample (the core demo's analysis,
  350 labels, 11 distinct scores), shuffling the rows changed the selected
  mode in 4 of 60 orders tested, which moved `unhelpful` from 0.519 to 0.452,
  its difference from `base` from -0.236 to -0.304, and its boundary card from
  OK to CAUTION. Each block of tied scores now goes wholly to the third that
  holds the middle of its ranks, and all 60 orders give the published numbers.
  Without ties, or when no block straddles a cut, the split is unchanged. With
  few distinct scores the thirds can be uneven or empty; an empty third is
  skipped, so "two-stage better in two regions" can mean better in every
  non-empty region. The core demo notebook, `examples/audit_correction.py` and
  the planning notebook's default run give the same numbers; its optional
  pilot refinement moves slightly (production configuration: σ²_eval 0.0109 to
  0.0114, recommended oracle fraction 53% to 52%). In a 600-analysis study on
  Arena-derived data (15 to 16 distinct judge scores, 60 labels per policy),
  27 analyses changed, by up to 0.024 in an estimate, with summary bias and
  RMSE within 0.001 and coverage within 0.01 of before.

### Documentation

- **What the `known_propensity` interval assumes.** It uses only each row's
  inclusion probability, so it matches independent labeling (simulated 95%
  intervals covered about 94% with about 100 labels) and is conservative with
  a fixed number of labels per stratum: slightly with judge-score strata,
  where the docs now say to keep it, and more with strata that predict the
  calibration residual. In simulations it was 1.1 to 1.4 times as wide as the
  actual error called for with a noisy pre-labelling flag for the residual's
  sign, and 1.6 to 3 times with strata built from the residual itself (an
  extreme case). `reference.md` and the interface and diagnostics READMEs say
  so, and point fixed-count designs with residual-predictive strata to the
  per-stratum analysis.
- **The per-stratum recipe's standard error now includes the variance of the
  stratum shares.** With shares `W_h = N_h / N` counted from the evaluation
  rows, `sqrt(sum_h W_h^2 SE_h^2)` (documented since 0.9.1) leaves out
  `sum_h W_h (mu_h - mu)^2 / N`, and simulated 95% intervals with judge-score
  strata covered as little as 77%. The `calibrated_mean_ci` docstring and
  `reference.md` give the full formula; leave the term out only with known
  population shares.
- New seeded slow tests check the `known_propensity` interval's coverage and
  its standard error against the actual error under independent and
  fixed-count labeling, with judge-score and residual strata, and the
  per-stratum recipe's coverage.

### Added

- **Label-selection sensitivity example** (`examples/label_selection/`,
  `examples/label_selection_sensitivity.ipynb`; contributed by Baixin Guo,
  #88). An offline notebook and runner showing how the choice of which rows
  get oracle labels biases estimates at a fixed budget of 60 labels per
  policy, on a pool derived from the Arena responses. With flagged-only labels
  that differ by policy, the paired interval lies below zero in all 100
  repetitions (true difference +0.009) and `compare_policies` reports it
  significant with no gate flagged. Random labels stay valid, and
  `known_propensity` does too, about twice as wide as needed with these
  residual-built strata.
- **ODSC AI West 2026 workshop lab** (`examples/workshops/odsc-2026/`). A
  hands-on calibration lab on public SummEval / G-Eval data, with Colab and
  local routes and an agent path. It stays pinned to `cje-eval==0.9.3`, the
  version it was presented and checked on.

## [0.9.3] - 2026-10-18

Agent skill text only. The library, its API, estimates and output are
unchanged from 0.9.2.

We pointed coding agents at `cje skill` with realistic requests and synthetic
data whose ground truth they could not see (8 scenarios, 3 agent models).
Agents computed CJE's numbers correctly every time. Their mistakes were in
what they reported and in checks only the user's data can answer. On
0.9.2, two of 24 runs led the simulated user to ship the wrong system (a
judge-only prompt sweep). Across 33 validation runs of this text and its
near-final draft, on the same scenarios plus a new one, none did, and none
reached a wrong conclusion.

### Changed

- **No labels means no answer (hard rule 1).** With judge scores only, or
  fewer than 4 labeled prompt clusters, the verdict is "Blocked" and the
  report carries no number from the `naive_direct` run, in any framing.
  Agents had ranked a judge-only prompt sweep "for context" and offered the
  judge's favourite as a fallback pick; in the test it was truly 5th of 6.
- **Self-selected feedback is not a label (hard rule 2).** Star ratings,
  thumbs, CSAT, complaints and tickets are named as self-selected, even
  when the user calls them ground truth. The verdict is "Undecided: the
  only labels are self-selected", and the fix is a fresh random sample.
  An outcome recorded for every response is not self-selected. Reshaping
  now includes a label-rate check by judge-score quintile within each
  policy.
- **Check judge identity (hard rule 3).** For scores the user hands over,
  tabulate any judge model, version or rubric column by policy; a mix that
  is uneven by policy is a blocker in the verdict line, an even mix a stated
  limitation. CJE does not read such a column.
- **No tie or cost wording (hard rule 4).** Saying or implying the policies
  are equal, close, tied, comparable or within noise is banned in every
  section, as is narrating which policy the point estimate favours; no cost
  or latency tiebreak unless the paired CI sits inside a margin declared
  before the results. Agents state both bounds of
  the paired CI in the user's units and size the labels that would settle
  it.
- **Borrowed calibration (hard rule 5)** gets a write-instead template, a
  guard against sizing new labels on the borrowed difference, and the note
  that any own labels remove the borrowed flag while about 20 are a floor,
  not a precision target.
- **Reporting.** The verdict comes first and has templates for blocked,
  self-selected and mixed-judge cases. A user's ship threshold is compared
  with the paired CI. Differences are reported as candidate minus baseline.
  Status codes get one plain-language gloss. A flagged gate has its own
  verdict line, and a boundary flag says where to add random labels. A
  rough label-count formula covers runs where every policy already has
  labels.
- **Status is not readiness.** `overall_status` GOOD does not cover label
  provenance, judge identity or decision readiness; agents quote
  `best_policy().decision_ready`.
- **Planning (reference).** The planner's `n_samples`, `m_oracle` and
  `total_cost` are per policy, and its `mde` assumes every compared policy
  gets that allocation: how to budget k candidates plus a baseline, MDE
  units from the rubric's declared endpoints, when an existing pilot can be
  credited to an arm, and why `fit_variance_model` logs REFUSE-LEVEL lines
  from its internal fits.
- **Labeling loop.** 20+ random items per policy on shared prompts,
  including variants the judge scores low, with raters blind to the policy
  (was 10–25 items); stratified designs declare `known_propensity`.
- **Fits in one tool output.** Claude Code keeps at most 30,000 characters
  of a command's output and otherwise shows a short preview, so `SKILL.md`
  stays under 28,500 characters (a test holds the limit) and opens with
  the stop checks. Detail moved to `reference.md`.
- **Smaller fixes.** Declared scales and what they change; named
  `AuditScenario` arguments; comparison dict keys; the `ci()` naming idiom;
  glossary rows for calibration RMSE and coverage; a Step 0 version
  guard: below 0.9.2 the skill says it does not match the installed package.

### Known limitations

- With small agent models (tested: Claude Haiku 4.5), reports still
  sometimes describe which way a non-significant point estimate leans or
  use tie wording, and in borrowed-calibration runs can lean toward the
  unlabeled policy under an "Undecided" verdict. The verdict line and the
  numbers were right in those runs.
- Library messages are unchanged in this skill-only release: `summary()`
  and `decision_note` still offer more labels or a transport audit as equal
  options, while the skill recommends the policy's own labels for a one-off
  decision.

## [0.9.2] - 2026-10-08

Safer first runs, for people and for coding agents. Estimates, intervals,
and the meaning of `significant` are unchanged, with one exception: a `NaN`
label in records now means unlabeled. That call used to raise, and with
`on_invalid="drop"` it used to delete the row, so those callers' estimates
change. Other visible changes: a policy whose calibration transfer is
unverified now has diagnostics status at least `warning` (raising
`overall_status`), `residual transport NOT_CHECKED` is no longer printed for
policies corrected by their own labels, and p-values below 0.1 print with
three decimals.

### Added

- **Borrowed calibration is explicit.** A policy with no oracle labels of
  its own borrows the calibration fitted on other policies' labels, and a
  policy on a plug-in route (`use_augmented_estimator=False`,
  `label_design="targeted_unknown"`) does not correct it with its own
  labels; its estimate and every difference involving it assume that
  calibration transfers, which the CI and p-value do not cover. `analyze_dataset` now
  logs one warning naming those policies and the labels whose calibration
  they borrow, and records `metadata["own_oracle_labels_by_policy"]` (each
  policy's own non-missing oracle labels used),
  `metadata["calibration_label_sources"]` (the policies, and
  `"calibration_data"` for `calibration_data_path`, whose labels the
  calibration was fit on) and `metadata["transport_unverified"]` (such
  policies whose transport audit is not `PASS`; empty when no calibrator
  was fit). `summary()` and `cje analyze` mark each one
  `[borrowed calibration]` (or `[uncorrected calibration]` on a plug-in
  route) and, before any ranking, print one named line
  for it saying the true difference can have either sign and what would
  settle it, by audit status and route (for `NOT_CHECKED`: label 20 or
  more of its responses at random, turn the augmented route back on for a
  plug-in policy with random labels, or audit transport on a held-out
  random sample of its responses sized with `plan_transport_audits`; after
  a `FAIL`: label, and do not re-audit to escape it); its paired
  differences end `[borrowed calibration: <policy>]` (or `[uncorrected
  calibration: ...]` / `[unverified calibration: ...]`), a pair whose CI
  excludes 0 only inside a PASS audit's `delta_max` ends `[within transport
  margin <m>]`, and when every printed pair whose CI excludes 0 is one of
  these, the summary says "No decision-ready winner" instead of leaving a
  lone significant pair to read as a result. That
  policy's diagnostics status
  (`status_per_policy`, hence `overall_status`) is at least `warning`; no
  policy is demoted for it. `compare_policies` and `compare_all_policies`
  results add `transport_unverified` and `conditional_on_transport` (None
  for results saved before 0.9.2, which do not record label provenance);
  `best_policy()` adds `decision_ready` and `decision_note`.
  `decision_ready` is True only when the winner beats every other usable
  policy in the paired comparison (each 95% CI above 0, and above the
  `delta_max` of any PASS audit the difference relies on), no policy in
  the comparison is transport-unverified or gate-flagged, and the winner
  was not reached by demoting a flagged leader; results saved before 0.9.2,
  or built by calling an estimator directly, are never decision-ready. A
  pair that excludes 0 only within a PASS audit's margin is marked
  `[within transport margin ...]` in `summary()`.
- **Paired differences in `summary()`.** With two or more policies,
  `summary()` prints each pair (with more than 10 pairs, those with the
  best point estimate) as
  `candidate - production: +0.038  95% CI [-0.027, +0.102]  p=0.22`
  (p unadjusted; with three or more policies it points to
  `compare_all_policies(adjust="bh")`; a pair involving a gate-flagged
  policy ends `[gate-flagged: <policy>]`), and "No reliable winner: every
  paired CI includes 0 (not evidence that they are equal)" when that holds.
  The best-policy line now reads
  `Best by point estimate: <policy> (point estimate, not a test)`, and
  `residual transport NOT_CHECKED` is listed only for a policy that borrows
  its calibration (an observed FAIL or INCONCLUSIVE is always listed). `cje
  analyze` prints the same lines in the same order.
- **`cje --version`** prints the installed version.
- **`compare_policies` takes policy names** as well as integer indices
  (`results.compare_policies("candidate", "production")`), and every
  comparison dict carries `policy1`/`policy2`. An unknown name raises
  `ValueError` listing the policies.
- `metadata["cje_version"]` records the installed version (it was None).
- **Data-quality warnings in `analyze_dataset`**, with no change to the
  analysis: policy names that collide after trimming, case-folding and
  `_`→`-`; repeated `(policy, prompt_id)` rows when no `row_id` is given;
  labels present on only one of two or more policies (folded into the
  borrowed-calibration warning when that one fires).
- **The agent skill ships in the package.** `SKILL.md` and `reference.md`
  are in the wheel at `cje/.agents/skills/cje/`, identical to
  `skills/cje/`. `cje skill` prints `SKILL.md` for the installed version,
  `cje skill --reference` prints `reference.md`, and `cje skill --path`
  prints their folder (`python -m cje skill` works when `cje` is not on
  `PATH`). `help(cje)` opens with the rules for coding agents, and the
  `analyze_dataset` docstring carries the CSV recipe, the label-provenance
  rule, `row_id`, exact policy names, and the borrowed-calibration rule.

### Changed

- **A `NaN` `oracle_label` in records is read as unlabeled**, with one INFO
  log per call, instead of raising `Oracle field 'oracle_label' must be
  finite`. This is the `NaN` pandas writes for blank cells. `None` or an
  omitted field still marks a row unlabeled, and other invalid labels
  (text, infinities, booleans) still raise. Through 0.9.1,
  `on_invalid="drop"` deleted those rows. The same holds for
  `calibration_data_path` files and `cje validate`; a transport probe still
  needs a real label.
- **The REFUSE-LEVEL warning prints the labeled range in the judge's own
  units** (e.g. 0–100, marked "judge-score units") instead of CJE's
  internal 0–1 scale.
- **`EstimationResult.ci()`'s error for a bad argument** (`ci(95)`,
  `ci("candidate")`) now says it takes a significance level and shows how
  to look intervals up by policy name.

### Documentation

- **README rewritten for people deciding whether to use CJE**: what it
  answers, then handing the work to a coding agent on the
  first screen (`pip install -U "cje-eval>=0.9.2"`, `cje skill`, and a fill-in
  prompt with the data path, the question, and how the labels were chosen),
  what you need, the 60-second quickstart with its new paired block, what it
  estimates, a compact fit table, two scoped evidence bullets, and a docs
  map. The quickstart now prints only `summary()`, whose paired block
  replaces its own `compare_all_policies()` loop. Detail moved rather than
  dropped: CSV/pandas recipes, where to put labels and unequal sampling
  rates to `skills/cje/reference.md` ("Your own data") and the interface
  README; the guardrails, audit states, best-policy demotion, and levels
  versus rankings to the diagnostics README ("Claims CJE refuses to make");
  the estimand, assumptions, how it works, why Direct mode only, and the
  full validation numbers to a new Methods section in the estimators
  README; the label-savings arithmetic to a new guide,
  `guides/evaluation-planning.md`. Links to the README's removed sections
  (`#how-it-works`, `#validation-against-reference-labels`,
  `#levels-rankings-and-production-outcomes`, `#why-direct-mode-only-no-ipsdr`,
  `#development`) now open at the top of the page.
- **Skill.** Step 0 at the top installs `"cje-eval>=0.9.2"` on Python
  3.10–3.13 and prints `cje.__version__`: on Python 3.9 a bare
  `pip install cje-eval` silently installs the legacy 0.5 line. A
  hard-rules block follows, with a new rule: a policy with no labels of its
  own and no transport `PASS` is never named the winner or called
  "significant" (the verdict is undecided, and a raw judge gap toward it is
  a red flag, not corroboration). Agents read `reference.md` with
  `cje skill --reference` or fetch the raw files with `curl`, not a
  summarizing web fetcher. Reports lead with the verdict (winner, no
  reliable winner, or undecided because ...), then the size and CI, then
  what would make it firm. `reference.md` documents the fields above, noting
  which versions have them.
- The estimators README described the estimand as the "mean calibrated
  reward of each policy on a shared prompt set"; it now matches the README:
  each policy's mean oracle label over the population the prompts were
  sampled from. The interface README no longer implies that
  `analyze_dataset` checks calibration reuse by itself: it audits transport
  only when given held-out probes.
- The README forest plot showed invented vendor-model results with no data
  source. It is now drawn from the shipped Arena sample by
  `scripts/make_readme_forest_plot.py`: calibrated estimates against mean
  labels on held-out responses, with each policy's audit state.
- The synthetic quickstart's policies are `production` and `candidate`
  instead of vendor-style model names; the numbers are unchanged.
- README: the quickstart's stale "Upgrading to 0.8.0" note is now a one-line
  pointer to this changelog. The scope table says CJE estimates a candidate
  model or prompt from its generated responses before shipping (with offline
  labels and a held-out audit), and describes the removed IPS/DR line as
  reweighting another policy's logged responses rather than as
  "counterfactual" estimation. The skill uses the same wording.
- Colab notebooks install 0.9.2 (were 0.7.1). The core demo's adversarial
  section now matches its own output: the calibration learned on the base
  policy, not the judge, inflates the adversarial policy's level, and the
  transport audit FAILs. The CLI text it quotes matches the current CLI.
- New-user pass on the README and skill: the quickstart prints the paired
  comparison (candidate - production +0.038, 95% CI [-0.027, +0.102]) and says
  `Best by point estimate` is not a test; why a policy without its own labels
  gets a narrower interval; a "Your own data" section (CSV/pandas with NaN ->
  None, where to put labels, `label_design="known_propensity"`); the estimand
  and assumptions; validation claims scoped (model-reference study, corrected
  coverage rerun); REFUSE-LEVEL range units and how to clear it without
  hand-picking; reused calibration labels as probes always pass
  (`observation_id` guards this); `compare_policies` indices follow the
  name-sorted `target_policies`. The skill and reference say how each version
  treats a NaN label (rejected through 0.9.1, read as unlabeled from 0.9.2),
  ask agents to establish label provenance, and require own labels or a
  transport `PASS` before naming an unlabelled policy the winner. Reference detail on audit
  states, best_policy demotion and the array API moved to the module READMEs.
- Planning notebook: judge-quality tiers match `explain()` (0.85 / 0.65 /
  0.40), the example session is internally consistent, the fitted-model R²
  is explained, and per-replicate coverage warnings from internal refits are
  silenced. The `simulate_variance_model` docstring uses the same tiers.

## [0.9.1] - 2026-10-06

Fixes. The augmented interval now takes its degrees of freedom from the
labelled prompts (wider, correctly covering intervals at small label counts);
calibration labels outside [0, 1] are rejected instead of silently clipped
(thanks to @cestercian, #72); dropped covariates are reported. Point
estimates are unchanged.

### Fixed

- **The augmented interval takes its degrees of freedom from the labelled
  prompts (issue #60).** On the default analytic path (`cluster_robust` in
  `CalibratedDirectEstimator` and `analyze_dataset`, and in
  `calibrated_mean_ci`), a policy whose estimate is corrected by
  representative labels took its interval's degrees of freedom from all of
  its evaluation prompt clusters, although the residual correction is a mean
  over the labelled ones, which carry most of the variance at small label
  counts. Its 95% interval covered 0.88 to 0.92 at 10 labelled prompts per
  policy and 0.91 to 0.935 at 20. The interval now splits the cluster-robust
  variance of the pseudo-outcome into labelled and unlabelled prompt
  clusters, scales the labelled part by `n_L / (n_L - q)` (`n_L` labelled
  clusters; `q` is 1 for weight one and 2 when the tuned slope is used), adds
  the oracle-jackknife variance once, and takes `min(n_L - q, Welch(n_L - q,
  K - 1), Welch(G - 1, K - 1))` degrees of freedom. The last term is the df
  of the previous interval: the Welch df is not monotone in the sampling
  variance, and without it a dominant oracle-jackknife term with few folds
  could narrow the interval. Point estimates do not change. Pairwise
  comparisons inherit the rule: the paired variance is split by prompts
  labelled for either policy, the labelled part takes the larger of the two
  scale factors, and the df is the smaller `n_L - q`, capped the same way.
- **Evidence.** In simulations through the public API (1,000 or more
  replicates per cell; graded, weak, binary and shifted judges; 10, 20, 30
  and 60 labelled prompts per policy), pooled coverage of the per-policy
  interval rose from 0.884-0.946 to 0.948-0.962 with a separately sampled
  calibration set (single rows and three rows per prompt), and from
  0.907-0.951 to 0.952-0.966 where the labels also fit the calibration
  (`calibrated_mean_ci`), which is mildly conservative at 10 to 30 labels.
  Paired differences in `compare_policies` rose from 0.884-0.957 to
  0.941-0.976 per cell; the highest cells are pairs whose two policies label
  different prompts at 10 labels each. Point estimates are bit-identical.
  Fewer than 10 labelled prompts were not simulated. Intervals widen by about
  21%, 9% and 3% at 10, 20 and 60 labelled prompts with weight one (31%, 13%
  and 4% with the tuned weight).
- **Tuned weight.** The interval counts the tuned slope as a fitted
  parameter but omits its delta-method variance. In the same simulations the
  tuned interval's coverage matched weight one's to within about a quarter of
  a point at 20 to 30 labels (pooled gaps 0.00, -0.26 and -0.22 points at 20,
  25 and 30), where 0.9.0 noted about 1 point below. The 20-label minimum for
  the tuned weight was calibrated under this interval. The 0.9.0 note's worst
  real-data setting (19 points below at 20 labels) was mostly transport bias,
  which no interval change addresses; it has not been re-measured.
- **New metadata.** `metadata["degrees_of_freedom"][policy]` has
  `df_method: "labelled_clusters"` for these policies, with
  `n_labelled_clusters`, `fitted_parameters`, `labelled_variance_inflation`,
  `labelled_variance_share` (before scaling), `labels_coupled` and
  `labels_coupled_fraction` (whether the labelled rows also fitted the
  calibrator; diagnostic only) and `oracle_df_cap_applied` (true when the
  oracle-jackknife term lowered the df below `n_L - q`). Pairwise entries in
  `metadata["pairwise_inference"]` carry `df_method`,
  `n_labelled_clusters`, `labelled_variance_inflation`,
  `labelled_variance_share` and `oracle_df_cap_applied`, but not the
  per-policy `fitted_parameters`, `labels_coupled` or
  `labels_coupled_fraction`. `calibrated_mean_ci` reports all of these
  fields under `diagnostics["cluster_robust"]` (`labels_coupled` is always
  true there, with fraction 1.0), where `se_cluster` is now the scaled
  sampling SE and `se_cluster_unadjusted` the plain CRV1 SE. The reported SE
  of these policies is no longer the CRV1 SE of `influence_functions` plus
  the oracle variance.
- **Very few labelled prompts.** With 2 to 5 labelled prompts (weight one)
  the interval has 1 to 4 degrees of freedom, is very wide, and a warning is
  logged. With one labelled prompt the policy has no interval: SE NaN,
  `se_method: "unavailable_too_few_labelled_clusters"`, listed in
  `inference_unavailable_policies`, with the new
  `metadata["inference_unavailable_reasons"]` (`"one_cluster"` or
  `"too_few_labelled_clusters"`, also filled on the bootstrap path).
  `compare_policies` refuses its pairs, and `compare_all_policies` raises
  `InferenceUnavailableError` for the whole table, as it already did for
  one-cluster policies; `to_dict(detail="portable")` skips the refused pairs.
- **Unchanged.** Bootstrap and `"auto"` intervals (`"auto"` resolves to the
  bootstrap in `calibrated_mean_ci` with partial labels, and in the
  estimator below 20 prompts or when calibration and evaluation share
  prompts) keep their percentile intervals, which still under-cover at small
  label counts (about 0.89 at 10 labels and 0.91 at 20 for a binary judge).
  Plug-in, oracle-only and known-propensity routes keep the cluster interval;
  the known-propensity pseudo-outcome is uncentred, which keeps that interval
  conservative at small label counts even with near-normal critical values.
  Saved results replay the intervals they were saved with.
- **Planning.** Planner measurements use this standard error, so planned
  label budgets rise by about 5%. That is conservative drift in the measurement,
  not a gain in accuracy. Planned MDE and power still use normal critical
  values, but a policy corrected by its `m` labels now gets an interval with
  at most `m - 1` degrees of freedom, so planned power is optimistic at small
  `m`: a plan for 80% power has about 77% at `m = 30` and about 70% at
  `m = 10` when the realised SE equals the planned one. The higher budgets
  follow the higher SE and leave no margin for the t quantile; only the
  planner's independent-policies assumption offsets this, for paired designs
  with positive covariance.
- `JudgeCalibrator.fit_cv` and `FlexibleCalibrator.fit` now raise a clear
  `ValueError` when oracle labels are non-finite or outside [0, 1], instead of
  silently clipping them into a constant calibrator.
- `fit_cv(..., quiet=True)` no longer emits the auto-mode covariate messages
  at INFO/WARNING.
- `calibrated_mean_ci` uses the same label check as `fit_cv`, so both give
  the same messages for out-of-range and non-finite labels (#68).
- **Dropped covariates are reported** (#67). Two-stage calibration needs at
  least 20 labelled rows to use covariates, for the full model and for each
  cross-fitting fold's training complement. Below that, the fit already ignored
  them while `selected_mode` said `"two_stage"`. CJE now emits a `UserWarning`
  (once per call: bootstrap refits and `fit_cv(quiet=True)` log it at DEBUG),
  reports `selected_mode == "monotone"` when the full model fell back, and
  records `covariates_used` and `n_folds_without_covariates` in
  `calibrated_mean_ci`'s `diagnostics["calibration"]`, in `calibrate_dataset`'s
  `calibration_info`, and in `analyze_dataset`'s new
  `metadata["calibration_info"]`. The fitted models, estimates and intervals
  are unchanged; bootstrap refits after a full-model fallback stay two-stage
  (each replicate falls back the same way) instead of refitting monotone with
  covariates. If a fallback fit collapses to a constant, the constant-fit
  warning points to the label count and the judge orientation, not to
  `calibration_mode='auto'`, which falls back the same way.
- **`calibrated_mean_ci` warns when covariates are ignored at complete label
  coverage** (#66), where it returns the direct outcome mean and fits no
  calibrator.
- **`calibrated_mean_ci` documents that it assumes representative labels**
  (#69). Stratified or oversampled labels bias it; until strata are supported,
  call it once per stratum and combine with the population shares `W_h`:
  `sum_h W_h mu_h`, standard error `sqrt(sum_h W_h^2 SE_h^2)`. The docstring
  and `skills/cje/reference.md` describe the workaround.

## [0.9.0] - 2026-10-04

Opt-in power-tuned weight for the residual correction, with guards. The
default estimator, its estimates and its intervals are unchanged from 0.8.1.

### Added

- **Opt-in power-tuned weight for the residual correction**
  (`correction_weight="tuned"` on `CalibratedDirectEstimator`,
  `calibrated_mean_ci`, and `analyze_dataset(estimator_config=...)`). The
  default stays `"one"`, the 0.8.x estimator, so estimates and intervals do
  not change on upgrade. The tuned weight is the least-squares slope of
  labelled outcomes on predictions over a policy's labelled rows, clipped to
  [0, 1]: the power-tuned weight of PPI++ (Angelopoulos, Duchi and Zrnic,
  2023, "PPI++: Efficient Prediction-Powered Inference"). It applies to
  representative label designs only (known-propensity designs keep weight
  one, because their Horvitz-Thompson form is uncentred and the slope is not
  its variance-optimal weight) and falls back to one below 20 labelled
  prompts per policy, when fewer than 5 labelled prompts differ from the most
  common outcome (with identical labels the tuned slope is zero, which made
  every pseudo-outcome constant and the standard error exactly zero), or when
  the predictions are constant. The cluster bootstrap re-estimates the weight
  in every replicate. The oracle-fold jackknife recomputes it on each fold's
  predictions, which are in-sample for most labelled rows, so its replicate
  weights run higher than the point's (interval coverage was not affected in
  simulations). The analytic standard error treats the weight as fixed.
- **When to opt in.** The tuned weight's gain over weight one is asymptotic.
  On 45 held-out settings from five public benchmarks, its pooled realised
  error was within about half a percent of weight one at 20 to 60 labels per
  policy (pooled RMSE ratio 1.004, 1.002 and 0.999 at 20, 30 and 60). Single
  settings ranged from about 3% worse in RMSE at 20 labels to clearly better
  where weight one over-corrects, mostly a calibration map that transfers
  poorly to the evaluated policy. Because the analytic interval does not
  carry the weight's estimation noise, tuned coverage averaged about 1 point
  below weight one at 20 to 30 labels (worst setting 19 points below at 20
  labels, 7 at 60). It optimises each policy's level, not paired differences.
- `metadata["point_estimator"]` reports, per policy, the weight
  (`correction_weights`, NaN where no residual correction applies), the reason
  (`correction_weight_reasons`), and the labelled rows and prompts it saw;
  `calibrated_mean_ci` reports the weight and reason in
  `diagnostics["correction_weight"]` on every inference path. When the
  residual correction is applied and every labelled outcome of a policy is
  identical, a warning is logged under either weight: if the calibration was
  fitted on those same labels it is constant too, and the interval is then
  not usable whatever the weight.
- Planning measurements pin `correction_weight="one"`, so a planned budget
  does not depend on the library default.

**Known and unchanged:** with few labelled prompts per policy the augmented
interval under-covers under either weight, because its degrees of freedom
count all evaluation clusters rather than labelled ones (issue #60); a fix is
planned for 0.9.1.

## [0.8.1] - 2026-09-27

Documentation maintenance release. Estimation and inference behavior is unchanged
from 0.8.0.

### Fixed

- Use absolute guide links in the package description so audit-correction and
  audit-budget guidance works on PyPI as well as GitHub.
- Clarify historical calibration labels, observed production responses, and
  unsupported counterfactual OPE. Distinguish policy levels from rankings and
  incremental annotation cost from total label acquisition cost.
- Qualify HealthBench's single retrospective replay and Arena's headline versus
  average results; document the scalar support threshold accurately.
- Update the portable agent skill with audit-budget planning, representative
  target-label correction, Langfuse export guidance, and fit/version provenance.
- Check guide snippets, package-description links, and the two-file skill install.

**Upgrade note:** No new calibrator migration is needed from 0.8.0. When upgrading
from an earlier release, refit saved two-stage calibrators from retained inputs
as described in the 0.8.0 notes below.

## [0.8.0] - 2026-09-27

Adds verified Langfuse imports and transport-audit budget planning, fixes
batch-dependent two-stage calibration, and documents the existing audit-label
bias correction workflow.

**Upgrade note:** Refit saved two-stage calibrators after upgrading. Their
empirical-rank boundaries must be rebuilt using the fixed prediction arithmetic.
Predictions at learned rank boundaries can differ from earlier versions.

### Added

- Import two frozen Langfuse experiments with `cje.bridges.langfuse.prepare`.
  Validate response identities, complete populations, and human-label provenance
  while preserving unlabeled responses. When native dataset-item versions are
  absent, require an explicit frozen dataset export.
- Provide a GET-only companion exporter in `scripts/langfuse_cje` that saves
  complete reads before validation and resumes offline. The converter ships in
  the package; the exporter runs from the repository. Core runtime dependencies
  are unchanged.
- Plan held-out transport-audit labels with `AuditScenario` and
  `plan_transport_audits`. Report required independent units, availability, and
  calibration-plus-audit human-label costs under declared Gaussian residual
  assumptions. The planner does not produce an observed audit PASS.

### Fixed

- Make two-stage calibrated predictions independent of prediction batch size and
  order. A fixed coefficient summation order prevents last-bit smooth-prediction
  changes from crossing empirical-rank boundaries. Training ranks and fold
  inference use the same arithmetic.
- Clarify that diagnostic audit inputs do not activate residual correction; add
  a tested example that reuses representative labels on evaluation rows while
  preserving the external calibration fit and recomputing uncertainty.

## [0.7.2] - 2026-09-13

Maintenance release for response draw identity and calibration guidance. The
estimation and inference algorithms are unchanged.

### Fixed

- Preserve `metadata.draw_idx` when loading fresh responses, reject conflicting
  top-level and metadata draw indices, and apply duplicate-draw checks to either
  representation instead of silently assigning new indices.
- Correct the API guide's small-label behavior: count independent prompt
  clusters, distinguish raw fallback from direct oracle estimates, and replace
  fixed labeling-percentage advice with sampling and precision requirements.

## [0.7.1] - 2026-09-09

Maintenance release for installed-package diagnostics and repository examples.
Core estimation and inference behavior is unchanged. Bridge scripts, notebooks,
and the agent skill are distributed through the repository.

### Fixed

- Show planning budgets in dollars, so a $500 budget is not rounded to $0K.
- Keep calibration and inference return types compatible with newer NumPy stubs
  without changing their numerical results.
- Preserve response-level label identity in integration bridges, accept sparse
  label sheets, reject ambiguous joins and OpenCompass model-name collisions,
  parse verdicts strictly, and return a failing exit status when CJE fails.
- Keep notebook transport audits independent of calibration, account for all
  planned comparisons, recover incomplete sample caches, and distinguish
  inconclusive audit results from passing results.
- Update the offset-versus-refit experiment to the current calibration API,
  require a CLI audit tolerance, and report graded audit outcomes with explicit
  comparison families and independent prompt clusters.
- Correct executable documentation and skill guidance for calibration inputs,
  prompt identity, inference settings, and estimator setup.

### Changed

- Require notebook execution dependencies in development, declare optional
  research dependencies, and run notebook, documentation, experiment, and
  isolated core-wheel checks in CI and release validation.
- Reuse unchanged expensive simulation fixtures across assertions while
  retaining their full simulation settings and acceptance checks.

## [0.7.0] - 2026-08-24

Default-inference release. Calibrated partial-label Direct evaluation now uses
prompt-cluster-robust sampling variance plus the delete-one-oracle-fold jackknife
by default, combines those variance components with a Welch–Satterthwaite effective
degrees of freedom, and reports the estimator's actual finite-sample interval on
every public output surface.

**Upgrade note:** calls that did not select an inference method may now return
analytic t intervals instead of refit-bootstrap percentile intervals. Set
`inference_method="bootstrap"` (or `inference="bootstrap"` in the array API) to
request bootstrap explicitly. Existing calls that pass `n_bootstrap` or
`bootstrap_seed` without a method continue to select bootstrap with a migration
warning.

### Changed

- **Calibration-aware jackknife is now the default Direct inference path.**
  `CalibratedDirectEstimator`, `analyze_dataset`, and `calibrated_mean_ci` now
  default calibrated, partial-label routes to prompt-cluster-robust sampling
  variance plus the delete-one-oracle-fold jackknife variance, with a t-based
  CI. Complete-oracle and uncalibrated default routes are also analytic but
  skip the calibration jackknife. The two variance components now use an
  approximate Welch–Satterthwaite effective df instead of applying `K - 1` to
  the whole interval regardless of the oracle component's variance share.
  This avoids the former flat ~1.4x width inflation when five calibration
  folds contribute only a small share of total variance. The additive variance
  procedure builds on the corrected v4 Arena analysis; the effective-df change
  is separately covered by coupled stochastic and same-row Monte Carlo tests
  (96% coverage in both 300-replicate checks). In the pre-registered 0.5.1
  planning-instrument experiment (2026-07-07, R=400/cell), the bootstrap
  instrument's SE ran 17–23% high while analytic cluster-robust + OUA tracked
  realized SE with ratios from 0.976 to 1.045.

  Refit bootstrap inference remains available via
  `inference_method="bootstrap"` / `inference="bootstrap"`. `"auto"` retains
  its adaptive few-cluster and calibration-coupling rules, but a run in which
  all evaluated policies have complete oracle coverage is now correctly treated
  as uncoupled because its point estimates do not use the calibrator. Analytic
  results record calibration/evaluation overlap in inference metadata; explicit
  bootstrap remains the joint-refit option when that resampling representation
  of dependence is desired.
  Public APIs that supply `n_bootstrap` or `bootstrap_seed` without an inference
  method select bootstrap with a warning for backward compatibility instead of
  silently ignoring those settings. When `cluster_robust` is explicit, the
  bootstrap-only settings are ignored with a warning. High-level results retain
  the request in `metadata["estimator_config"]` and record the normalized values
  actually used in `metadata["estimator_config_effective"]`.

  CLI, notebook, and estimate-plot output now use the interval actually stored
  by the estimator (finite-df t or bootstrap percentile) instead of rebuilding
  `estimate ± 1.96 × SE`. Planning summaries, serialized plans, and dashboards
  now label their MDE and power calculations as asymptotic-normal and require
  confirmation against the realized finite-sample interval.

## [0.6.0] - 2026-07-26

Correctness and claim-calibration release. This version makes scale handling explicit,
separates scalar score support from residual transport, and replaces zero-null transport
testing with a predeclared practical-equivalence contract. (First published as
`0.6.0rc1` earlier the same day; the final release additionally includes the
"Changed since 0.6.0rc1" items below.)

**Upgrading from an earlier release? Read [MIGRATING-0.6.md](MIGRATING-0.6.md)** — a
one-screen summary of the breaking changes, the transport regrade table, and the
expected numeric drift.

### Changed since 0.6.0rc1

- The no-margin transport-audit warning is a forward-looking `UserWarning` stating
  the consequence (status can only be `NOT_GRADED`; pass `delta_max` to grade)
  instead of a `FutureWarning` reciting prior-version vocabulary, and the
  high-level `TransportAuditConfig` path suppresses only that specific message.
- Documentation presents current behavior throughout: `MIGRATING-0.6.md` is a
  one-screen delta for pre-0.6 users, and version-contrast narration was removed
  from the README, PLAYBOOK, module READMEs, examples, and the bundled agent
  skill. Runtime error tombstones keep their version pointers.

### Breaking

- **Python 3.10+ required** (`python = ">=3.10,<3.14"`). Python 3.9 is dropped: the
  locked numpy 2.2 / scipy 1.15 stack has no 3.9 support, and CI now provably runs
  every declared interpreter (3.10–3.13) instead of silently testing 3.12 everywhere.
- **The high-level analysis API is keyword-only and no longer exposes the removed
  `logged_data_path` argument.** Direct evaluation uses `fresh_draws_dir` or
  `fresh_draws_data` (exactly one — passing both now raises); logged judge-plus-oracle
  rows remain valid calibration input via `calibration_data_path`.
  `analyze_dataset(logged_data_path=...)` now raises a plain `TypeError` (the curated
  migration message survives on the CLI and logged-data file detection); removed
  estimator names still return migration guidance for users who need the frozen 0.3.x
  OPE line.
- **Residual transport is regraded: five states, and a practical margin is required to
  grade.** `audit_transportability` and the array `transport_audit` accept
  `delta_max`, `cluster_ids`, `sample_weights`, `covariates`, `family_size`, and
  `min_effective_clusters`. `PASS` requires the simultaneous CI for
  `E[Y - f(S, X)]` to lie wholly inside `[-delta_max, +delta_max]`; `FAIL` requires
  the CI to be wholly outside; overlap is `INCONCLUSIVE`; omitting `delta_max` is
  `NOT_GRADED` — and emits a `FutureWarning` for one release cycle, because 0.5.x
  graded the same call `PASS`/`WARN`/`FAIL` under a zero-null test (un-migrated gate
  code is otherwise silently fail-open on `status != "FAIL"` and fail-closed on
  `status == "PASS"`). A policy without a supplied probe is `NOT_CHECKED` in
  high-level results. Fewer than 20 effective independent clusters withholds `PASS`
  (`INCONCLUSIVE`), but a CI wholly outside the margin still grades `FAIL` below the
  floor, so an under-sized probe cannot defeat the hard gate.
  `simultaneous_confidence_level` reports the family-wise Bonferroni level (1 − α);
  the new `per_audit_confidence_level` reports each interval's nominal level
  (1 − α/K). The former zero-null `PASS` / `WARN` / `FAIL` rule and hard-coded
  0.05 cutoff are removed. Manually constructed legacy `WARN` diagnostics normalize
  to `INCONCLUSIVE`, and `coverage` remains a deprecated display-only alias for
  `probe_bin_occupancy`.
- **Fully observed policies report the direct oracle mean, and complete oracle
  coverage fits no calibrator.** A policy whose evaluation rows all carry oracle
  labels routes to its raw weighted oracle mean (`direct_oracle`) instead of a
  calibrated-plus-residual estimate — a different (better) estimator whose values
  will not match 0.5.x, even in mixed-coverage analyses. At complete coverage
  `calibrated_mean_ci` returns `calibrator=None`; `analyze_dataset` still fits and
  attaches a calibrator (for transport audits) whenever ≥ 4 labeled prompt clusters
  exist even if every policy routes `direct_oracle` — its `results.calibrator` is
  `None` only when no calibrator could be fit (no oracle labels, or fewer than 4
  labeled clusters). Check for `None` before reusing a calibrator for a transport
  audit (MIGRATING-0.6.md §6 shows the reuse pattern). Calibration-only boundary and
  residual diagnostics remain descriptive but cannot gate an estimate that does not
  use the calibrator.
- **Calibrator objects exposed by public APIs operate in caller units.** Public judge
  scores go into `predict`; predictions and residual margins use the caller's oracle
  scale. Internal normalization remains an implementation detail. Mixed source scales
  must be declared or rejected rather than silently pooled.
- **Diagnostic evidence never silently replaces the requested estimand.** Display
  surfaces (the CLI and `summary()`) keep the highest point estimate visible with its
  limitations adjacent. Scalar `REFUSE-LEVEL` metadata restricts absolute level claims
  from that fit; it does not assert that rankings remain valid.

### Added

- `TransportAuditConfig` integrates independent, per-policy oracle probes with
  `analyze_dataset`. Every target policy receives an explicit transport state; missing
  probes are `NOT_CHECKED`, missing margins are `NOT_GRADED`, low-power or boundary-
  crossing audits are `INCONCLUSIVE`, and an observed `FAIL` augments the existing gate
  without erasing or replacing the point estimate. Matching CLI flags accept per-policy
  probe files and margins.
- Prompt-cluster sandwich uncertainty, Kish effective-cluster counts, analysis weights,
  fitted covariates, and Bonferroni family adjustment for held-out residual audits.
- Plan-specific variance components and shares on `EvaluationPlan`, serialized as
  `sigma2_eval / n` and `sigma2_cal / m` contributions. `SimulationPlanningResult`
  records a JSON-compatible `scenario_fingerprint` containing its DGP version, inputs,
  seed, costs, and variance-measurement instrument.
- Focused regression suites for equivalence boundaries, repeated clusters, weighting,
  covariates, family adjustment, public-unit residuals, exact two-sided power, score
  balance terminology, and simulation provenance.

### Changed

- **Bootstrap scheme replaced** (methodology change, not a bug fix): multinomial
  cluster resampling with resample-until-valid retries → positive exponential
  mean-one cluster weights (Bayesian cluster bootstrap) with no retries — retrying
  conditioned inference on "easy" bootstrap worlds and biased SEs down. Requesting
  calibration mode `"auto"` now re-runs mode selection in every weighted replicate,
  so model-selection uncertainty enters the interval. Same-seed CIs differ from
  0.5.x; the scheme is validated against analytic cluster-robust SEs and a
  Monte-Carlo coverage cell in the test suite, and results record
  `bootstrap_scheme: "positive_exponential_cluster_weights"`.

  *Measured upgrade impact* (R=200 paired replicates on the fully-labeled
  Arena corpus, n=1000 prompts, m=100 oracle labels on the base policy,
  identical seeds/draws per version; full report:
  <https://github.com/cimo-labs/cje-arena-experiments/blob/main/UPGRADE-COMPARISON-0.6.0.md>):
  - Supported policies: point estimates statistically unchanged (mean shift
    ≤ 0.02 SE); 95% CIs narrower by up to ~9–12% at small label budgets
    (m≈100), attenuating to ~2–5% as the labeled sample grows (a second
    harness run at larger budgets confirmed the attenuation); empirical
    coverage unchanged within binomial noise (94.5% both versions on the
    oracle-carrying policy).
  - Individual replicates can move a point estimate by up to ~4 SE when
    per-replicate calibration mode selection flips (rare; mean |shift| is
    ≈ 0.08–0.2 SE) — expect same-data results to differ slightly from 0.5.x.
  - Gate-flagged far-shift policies (transfer bias): identically flagged in
    both versions (104/200 replicates), but 0.6.0's SE is ~24% smaller there,
    so an already-miscovered CI gets worse (13.0% → 7.5% coverage on the
    Arena `unhelpful` policy). Flagged estimates were never trustworthy;
    with `reliable_only=True` they are not crowned. Do not interpret a
    flagged policy's CI.
  - Runtime: the default `analyze_dataset` bootstrap path is ~3.7× slower
    (mean 9.7s → 35.6s per call on the Arena workload) because every
    replicate refits under exponential weights with mode re-selection.
- **`best_policy()` keeps the 0.5.0 safety default** (`reliable_only=True`: a
  gate-flagged raw argmax is demoted and the best gate-passing policy is returned),
  and the demotion is now loud instead of quiet: the demoted argmax travels as
  `runner_up` with its gate reasons in the new `runner_up_reasons`, a warning is
  logged, and `summary()` prints both the raw point-estimate winner (with
  limitations) and the returned reliable winner. `reliable_only=False` returns the
  raw argmax with `flagged=True`.
- **Ingestion is loud by default.** Invalid records raise with file/line context on
  every path (`analyze_dataset`, directory/single-file/in-memory fresh draws, and the
  calibration-data loaders); pass `on_invalid="drop"` to filter instead — drops are
  counted and logged, never silent (`strict` is retained as a compatibility no-op).
  Top-level/metadata field conflicts are now invalid records under that contract;
  explicit duplicate `(prompt_id, draw_idx)` rows are conflicting row identities and
  **always raise** with both conflicting rows identified, regardless of `on_invalid`
  (omit `draw_idx` to auto-assign sequential indices — `on_invalid` governs only
  per-record validity errors such as malformed fields and corrupt JSON lines).
  `prompt_id` auto-generation is retained from 0.5.x: records
  without one get a stable hash of the `prompt` field, identically across the
  directory, single-file, and in-memory paths.
- **Calibration fold assignment is balanced cluster round-robin, not
  `hash(prompt_id) % k`.** `fit_cv` assigns whole oracle prompt clusters to folds by
  a seeded-blake2b sort with round-robin assignment (fold sizes differ by at most one
  cluster, so small oracle slices cannot yield empty folds) and resolves the fold
  count from unique labeled clusters; `calibration_info["n_folds"]` records the count
  actually used. Cross-fitted quantities therefore differ numerically from 0.5.x at
  identical seeds, and fold membership now depends on the whole oracle cluster set —
  the docs' former "canonical hash-fold" stability claim (`same prompt_id → same fold
  regardless of filtering`) no longer applies to calibration folds.
  `get_fold`/`get_folds_for_prompts` remain exported but no longer predict
  calibration fold assignment; module docs were reconciled accordingly.

### Fixed

- Exact calibration provenance now retains base sample weights, row identities,
  prompt clusters, and covariates. Bootstrap refits multiply rather than replace base
  weights, representative-label augmentation uses the weighted ratio functional, and
  weighted ECDF ties and integer-score OOF buffers are order- and dtype-safe.
- Direct estimates are assembled in declared policy order (the full-coverage
  `direct_oracle` routing itself is listed under Breaking).
- Bootstrap and analytic inference now share the augmented point functional. Per-policy
  cluster sufficiency, oracle-jackknife availability, degrees of freedom, full-oracle
  bootstrap, and paired-versus-unpaired policy comparisons are recorded and enforced
  route by route.
- Analytic pairwise inference refuses pairs where either policy has fewer than two
  unique prompt clusters (the centered influence contributions of a one-cluster
  policy are identically zero, so the stored pair SE silently reflected only the
  other policy's variance). The analytic path now records
  `metadata["inference_unavailable_policies"]` so `compare_policies` raises
  `InferenceUnavailableError`, matching the bootstrap path's contract.
- `ResultUnits.estimand` and `normalization.results_scale` derive from the
  calibration/claim-tier state alone. A user-declared `output_scale` changes the
  display axis only — it no longer relabels a raw-judge or mixed run as
  `oracle_mean`, and mixed direct-oracle/raw-judge runs stay on the internal unit
  scale (declared output scales are ignored there with a warning).
- `fit_cv` with an unsorted integer-index `oracle_mask` reordered compact oracle
  labels to ascending-index order but left a compact `sample_weight` in caller
  order, silently misaligning every (label, weight) pair; compact weights now
  follow their labels under boolean masks and sorted or unsorted index masks.
- Result serialization preserves percentile-CI alpha, JSON-encodes standard timestamp
  values, retains recomputable independent comparisons, and rejects invalid policy
  indices. CLI validation now shares scale, strict-loading, alias-conflict, and graded
  uncalibrated behavior with analysis.
- The scalar boundary card is now explicitly limited to observed judge-score range
  support. It does not stand in for residual transport, covariate support, or ranking
  validity; empty evidence is inconclusive rather than successful.
- `EvaluationPlan.power_to_detect` now evaluates both rejection tails. At zero effect it
  returns `alpha`, and power is symmetric in the effect sign.
- The planning KS diagnostic is now a **judge-score balance check**. Failure to reject a
  labeled-vs-unlabeled score difference no longer claims random or ignorable labeling;
  the sampling design must justify that assumption. The old private helper name remains
  as a compatibility alias returning the claim-calibrated schema.
- Planning output no longer presents raw fitted variance coefficients as variance shares.
- The README quickstart uses the same 20 prompt IDs for both policies, states the
  calibration-transfer assumption, and documents the separate held-out audit. The
  operational playbook now uses explicit margins, independent clusters, sampling
  probabilities, simultaneous inference, and all five residual-audit states.

### Release qualification

- CI installs from the committed Poetry lock, enforces formatting, typing, the fast test
  suite, and a project coverage floor on every declared interpreter (3.10–3.13;
  `POETRY_VIRTUALENVS_PREFER_ACTIVE_PYTHON` makes the matrix real). A scheduled
  workflow runs the slow/statistical tests.
- The replaced bootstrap scheme is pinned statistically: bootstrap SEs must land
  within [0.7, 1.3]× of the analytic cluster-robust SE on seeded clustered data
  (raw-oracle, calibrator-refit, and paired-difference routes), plus a slow
  Monte-Carlo cell asserting ≥ 88% empirical coverage of the default bootstrap
  path against a known truth.
- Publishing is tag-driven. The workflow verifies tag, package version, and changelog
  agreement; runs the full qualification suite; builds once; installs and smoke-tests the
  wheel; then publishes those exact artifacts via PyPI trusted publishing.

## [0.5.1] - 2026-07-07

Pairwise-inference fix and planning-instrument switch. Per-policy estimates, standard
errors, and CIs are bit-identical to 0.5.0 on every path (verified at full float
precision on the README quickstart); only pairwise comparisons and planning outputs
(`fit_variance_model` / `simulate_variance_model` and the plans built on them) change.

### Changed

- **Planning's internal SE instrument switched from bootstrap to analytic
  cluster-robust (+ OUA)**. `fit_variance_model` and `simulate_variance_model` measured
  each grid allocation with `{"inference_method": "bootstrap", "n_bootstrap": 200}`; they
  now use `{"inference_method": "cluster_robust"}` (the OUA oracle jackknife is applied
  by `analyze_dataset` by default). A pre-registered instrument experiment (2026-07-07,
  R=400 replicates/cell on the power-review DGP, MC-SE ~0.04) found the bootstrap
  instrument runs +17–23% hot at pilot-scale label counts — reported-SE/realized-SE
  ratios 1.232 at (n=200, m=30), 1.184 at (500, 50), 1.166 at (1000, 100), and 1.090 at
  (4000, 200) — while cluster_robust+OUA tracks the realized SE of the production
  estimator within [0.976, 1.045] at every cell (1.022, 1.026, 1.045, 0.976
  respectively). **Heads-up:** budgets planned at pilot scale will come out roughly
  15–20% smaller than 0.5.0's for the same pilot — the old budgets were inflated by the
  hot instrument, not by real variance. The analytic instrument is also ~30x faster per
  measurement, and because its SE has higher subsample-to-subsample dispersion, the
  default `n_replicates` rises 5 -> 50 in `fit_variance_model` and
  `simulate_variance_model` (R² ~0.85 on the bundled arena pilot in a few seconds,
  vs R² 0.26-0.40 at 5; the old bootstrap instrument at 5 replicates took ~30s and
  its apparent stability came from the same inflation the switch removes). The separate
  PAIRED-comparison disclosure (MDE assumes independent policies; paired evals typically
  detect ~1/√2 smaller differences) is unchanged.

### Fixed

- **`compare_policies` difference CIs were anti-conservative on near-tie pairs (bootstrap
  path)**. In the pre-registered PPI comparison experiment (multi-policy arm, even
  allocation), near-tie pairs (true gaps ≤ 0.0127) were declared significant in ~90% of
  replicates, with 36–47% wrong-sign rates among those calls. Mechanism: the reported
  estimate is θ̂_aug — whose residual correction is a mean over ~10 oracle labels — but
  the difference SE came from full-data plug-in influence functions that contain none of
  that noise. `compare_policies` now performs paired inference over the (B × P) bootstrap
  replicate matrix that `cluster_bootstrap_direct_with_refit` already computes (one joint
  cluster resample + one calibrator refit per replicate — genuinely paired) and previously
  discarded: `se_difference` is the standard deviation of the per-replicate deltas, the CI
  is their percentile interval, and the p-value is an add-one smoothed two-sided sign test
  with floor 2/(B+1). Reported as `method: "paired_bootstrap"`. Well-separated pairs are
  unaffected (0% sign errors, power 1.0 in the same experiment).

### Added

- **`EstimationResult.bootstrap_samples`** — typed (B, P) bootstrap replicate matrix
  (columns follow `metadata["target_policies"]`), attached by the bootstrap inference
  path and denormalized to the original score scale. Omitted from `to_dict()`/JSON
  export (a small shape summary is serialized instead).
- **`compare_policies` reports its inference basis** in a new `method` key, dispatching
  best-first: `paired_bootstrap` → `paired_if_oua` → `paired_if_legacy` →
  `independent_conservative`. The `paired_if_legacy` label is the pre-0.5.1 IF z-test
  with byte-identical numerics; it now fires only for deserialized pre-0.5.1-style
  results that carry influence functions but no bootstrap matrix or pairwise-inference
  metadata.
- **Analytic-path pairwise inference (consistency addition, not a defect fix)** — the
  cluster-robust path now stores `metadata["pairwise_inference"]` per pair: a sampling SE
  with an explicit pairing basis (`index_paired` / `prompt_paired` / `independent`)
  combined with the oracle-jackknife variance of the *difference*, consumed by
  `compare_policies` as a t-test (`method: "paired_if_oua"`). On this path a near-tie
  no-op is the correct behavior: both policies share one calibrator, so calibrator error
  cancels in the difference when F̂_i ≈ F̂_j — unlike the bootstrap path's per-replicate
  residual-correction noise, which is real and is now measured.
- **`compare_all_policies(alpha=0.05, adjust=None)`** — every (i < j) pair via
  `compare_policies`, each dict carrying `policy1`/`policy2` names; `adjust="bh"` adds
  Benjamini–Hochberg `p_adjusted`/`significant_adjusted` for many-pair audits.

## [0.5.0] - 2026-07-06

Consolidation release. One calibrator path, one estimator, one ingestion layer, a flattened
interface with typed results, and slimmer packaging. The README quickstart output is
byte-identical to 0.4.3, and all estimates and standard errors on the default paths are
unchanged to float equality. (Combines the 0.5.0 work merged as PRs #28-#31 plus this
release PR.)

### Breaking

- **`result.best_policy()` returns a gate-aware `PolicyVerdict`** (name, index, estimate,
  flagged, all_flagged, runner_up) instead of a naive argmax `int`. A flagged argmax is
  demoted (recorded as `runner_up`) and the best reliable policy wins; if everything is
  flagged, the argmax returns with `all_flagged=True`. Use `verdict.index` for the old
  value. The CLI's best-policy rendering consumes this verdict.
- **`estimator_config` is validated**: unknown keys raise a ValueError listing the valid
  keys (`oua_jackknife`, `inference_method`, `n_bootstrap`, `bootstrap_seed`,
  `use_augmented_estimator`, `paired_comparison`); a user `oua_jackknife` now OVERRIDES
  the pipeline default instead of raising a duplicate-keyword TypeError; passing
  `reward_calibrator` raises "reward_calibrator is managed by analyze_dataset".
- **Calibration files must be in [0, 1]**: `calibration_data_path` values outside [0, 1]
  raise a hard error naming the observed range instead of being silently filtered.
  Rescale the file, or pass the data in-memory via `fresh_draws_data` / on disk via
  `fresh_draws_dir` (both auto-normalize any bounded scale).
- **`fit_cv` without `prompt_ids`** now synthesizes stable row-index ids and uses the
  canonical hash-fold path (the legacy KFold+blake2b fallback is deleted), so fold
  assignments change for prompt-id-less direct `fit_cv` calls.
- **The undocumented `{policy}_fresh.jsonl` file pattern is dropped** — use
  `{policy}_responses.jsonl` or `{policy}.jsonl` (see `cje.data.ingest.POLICY_FILE_PATTERNS`).
- **Packaging**: the wheel no longer ships `cje.tests`; `pandas` is no longer a dependency;
  `seaborn` is no longer installed by the `viz`/`all` extras (they now pull matplotlib only).
- **Removed names** (tombstones raise ImportError/ValueError pointing at the replacement):

| Removed | Replacement / rationale |
|---|---|
| `BaseCJEEstimator` (`cje.estimators`, `cje.advanced`) | Merged into `CalibratedDirectEstimator` — its only subclass. Also gone: `get_influence_functions`, `diagnostic_config`, the `run_diagnostics` knob (diagnostics are always built). |
| `AnalysisService`, `AnalysisConfig`, `cje.interface.factory` (`create_estimator`, `get_estimator_names`, `REGISTRY`, `BuilderFn`) | Call `analyze_dataset` — it owns the whole Direct-mode pipeline as module-level functions in `cje/interface/analysis.py`. Estimator-name validation lives in `cje/interface/_removed.py`; every 0.4.0 migration-error message is unchanged verbatim. |
| `calibrate_from_raw_data`, `calibrate_judge_scores` (`cje.calibration`, `cje.advanced`) | `calibrate_dataset`, `JudgeCalibrator.fit_cv`, or `cje.calibrated_mean_ci`. |
| `JudgeCalibrator.fit_transform`, `.predict_all`, `.index`, `.has_fold_models`; `FlexibleCalibrator.index`, `.get_diagnostics`, `.iso_reg` | `fit_cv` is the only fitting path (cross-fitted). |
| `calibrate_dataset(enable_cross_fit=False)` | Raises — cross-fitted calibration is the only mode. |
| `CalibratedDirectEstimator` params `calibration_data_path` (inert TODO stub), `calibration_policy`, `use_multipolicy_eif` shim; the `"analytical"` inference alias | Transport experiments call `cluster_bootstrap_direct_with_refit(calibration_policy_idx=...)` directly; use `inference="cluster_robust"`. |
| `cje.diagnostics.compare_policies_bootstrap` | Half-finished, zero production callers — `EstimationResult.compare_policies(i, j)`, or paired contrasts from the returned `bootstrap_matrix`. |
| `plot_calibration_comparison` (`cje`, `cje.visualization`, `cje.advanced`; whole `visualization/calibration.py`) | Removed; calibration quality lives in `results.diagnostics` (`calibration_rmse`, `calibration_coverage`). |
| `EstimationResult.plan_allocation` | `fit_variance_model` + `plan_evaluation`. |
| `cje.simulate_planning_sweep` (also from `cje.diagnostics`) | Loop `simulate_planning` yourself. |
| `cje.utils.export.export_results_csv`, `cje.utils.aggregate_diagnostics`, `cje.utils.analyze_diagnostics`, `cje.utils` matplotlib re-exports | JSON export (`export_results_json`) is the canonical serialized form; plots live in `cje.visualization`. |
| `cje.diagnostics.display.format_diagnostic_comparison`, `DirectDiagnostics.to_csv_row`, `DirectDiagnostics.from_dict` | Unused display/serialization surface. |
| `Sample.base_policy_logprob`, `Sample.target_policy_logprobs` (+ validators), `Sample.get_importance_weight`, `LogProbStatus`, `LogProbResult` | OPE-era schema. Logprob fields in input FILES are still accepted-and-ignored; the data model simply no longer carries them (no more fabricated dummy logprobs internally). |
| `Dataset.validate_policies_exist`, `Dataset.filter_valid_samples`, `Dataset.summary` | Dead data-layer surface. |
| `DatasetFactory` / `DataSource` / `InMemoryDataSource`, `reward_utils.py` | `load_dataset_from_jsonl` calls `DatasetLoader` directly. |
| `save_fresh_draws_to_jsonl`, `FreshDrawSample.fold_id`, dead fold helpers, per-prompt `FreshDrawDataset` helpers | Unused; `draws_per_prompt` is now a computed property. |
| `BoundaryCard.estimator_gap` (+ `boundary_card`'s `est_calips`/`est_dr` params) | Never populated by the 0.4.x pipeline; serialized cards no longer carry an always-None key. |

Note: `IPSDiagnostics` — which the 0.4.0 notes said would be removed in 0.5.0 — is RETAINED
as a deprecated alias of `DirectDiagnostics` and is now slated for a future release.

### Fixed

- **`estimator="direct"` vs `"calibrated-direct"`**: the names are aliases of the one
  calibrated estimator. The CLI's pre-mapping of the name is deleted so
  `metadata["estimator"]` records the same resolved name from both surfaces, and the docs
  no longer claim `"direct"` skips calibration (whether calibration runs is driven solely
  by oracle-label availability).
- **CAUTION boundary cards now reach the status ladder**: a CAUTION card yields
  `Status.WARNING` for that policy (previously unreachable — CAUTION left the policy
  GOOD); WARNING does not flag the policy or refuse level claims.
- **`predict_oof` raises on fold ids with no fitted model in every mode** (previously only
  monotone raised; flexible modes silently fell back to the full model), and
  `get_oof_predictions` requires the fold ids from the `fit_cv` result instead of silently
  substituting full-model predictions when fold info looked wrong.
- **`build_direct_eval_table` raises the same actionable error as
  `CalibratedDirectEstimator.fit()`** when a required covariate is missing from a sample's
  metadata (it used to NaN-fill silently).
- **Bare `{policy}.jsonl` directories now load end-to-end**: discovery, loading, and the
  CLI resolve policy files from the same pattern list, so any layout that is discovered is
  guaranteed to load.
- **0–100/Likert files on `fresh_draws_dir` no longer crash** — directory input gets the
  same joint scale detection + `NormalizationInfo` as in-memory data (verified
  dir-vs-dict bit-identity on a 0–100 scale).
- **`confidence_interval()` is raise-free on both inference paths** (consults the typed
  `ci_info` first, falling back to metadata sniffing for older results); requesting a
  different `alpha` than the stored bootstrap alpha logs a warning on both paths.
- **`import cje.advanced` no longer loads matplotlib** (plot names resolve lazily);
  `cje.visualization._require_viz(name)` is the single source of the
  `pip install "cje-eval[viz]"` ImportError hint.
- **`plan_evaluation`/`plan_for_mde` log a warning when planning on a variance model with
  `fit_ok` False** (previously the only guard was a verbose-mode print).
- **`EstimationResult.to_dict()` no longer clobbers diagnostics**, and stale IPS/DR and
  teacher-forcing error strings were replaced with Direct-mode wording.
- **Docs truth pass**: subpackage READMEs, PLAYBOOK.md, and the agent skill scrubbed of
  every removed name; label-tier docs now match measured behavior (0 labels → loud
  `naive_direct` fallback; 1–3 → hard error — since 0.6.0, 1–3 labels instead fall
  back to the same loudly-flagged `naive_direct` tier in `analyze_dataset`; 4–9 →
  fold auto-reduction with noisier CIs);
  `compare_policies` gained its first tests and a docstring note that its
  influence-function z-test SE basis differs from the headline bootstrap SEs.

### Added

- **Typed results on `EstimationResult`** (metadata mirrors keep being written and stay
  the serialized source of truth): `result.summary()` (compact text report — the `cje`
  package docstring example runs as written), `result.best_policy()` → `PolicyVerdict`,
  `result.gates` → `Dict[str, GateResult]`, `result.target_policies`, and `result.ci_info`
  (`CIInfo`, written by the estimator on both inference paths).
- **`cje.data.ingest`**: `POLICY_FILE_PATTERNS`, `resolve_policy_file`,
  `read_aliased_field`, `resolve_prompt_id`, `read_jsonl_records`,
  `fresh_draws_data_from_file` — one file-pattern resolver shared by discovery, loading,
  and the CLI. `fresh_draws_dir` also accepts a single multi-policy JSONL file path.
- **`cje.calibration.resolve_n_folds(n_oracle, requested_folds)`**: the 4–9-label fold
  auto-reduction moved from `analyze_dataset`'s service layer into `fit_cv`, so every
  caller gets it — e.g. `calibrated_mean_ci` with 8 labels now succeeds (with the
  fold-reduction warning) instead of raising.
- **Shared inference recipes in `cje.diagnostics.robust_inference`**:
  `oracle_jackknife_estimates` (the leave-one-oracle-fold loop),
  `combine_cluster_and_oracle` (the SE/df combining rule), and `oracle_jackknife_variance`
  (moved from the estimator base class) — previously triplicated across the base
  estimator, the direct estimator, and the array API. Plus
  `cje.diagnostics.boundary_card_dict` (card + serialization + REFUSE-LEVEL warning,
  shared by the estimator and `calibrated_mean_ci`).
- **Planning polish**: `simulate_planning` gained `m_min` (forwarded to `plan_evaluation`;
  default 30, matching); `FittedVarianceModel.fit_ok` property (`r_squared >= 0.5`).
- **0.5.0 tombstones**: the highest-traffic removed names (`BaseCJEEstimator`,
  `calibrate_from_raw_data`/`calibrate_judge_scores`, `plot_calibration_comparison`,
  `compare_policies_bootstrap`) raise informative ImportErrors naming the replacement;
  all 0.4.0 tombstones keep working (pinned by tests).
- **CI**: Python 3.11 added to the test matrix (now 3.9–3.13 complete).
- **Docs**: "Migrating from 0.4.x" section in the agent-skill reference; typed-results
  documentation in the data and interface READMEs; canonical status-ladder mappings
  documented in the diagnostics README.

### Changed

- **One cross-fitted isotonic implementation**: `JudgeCalibrator` delegates every mode
  (monotone / two_stage / auto) to one `FlexibleCalibrator`; the two previous
  implementations are numerically equivalent for oracle labels in [0, 1] (which every
  supported entry point guarantees). `predict_oof(scores, fold_ids, covariates)` is the
  single OOF entry point.
- **Normalization on ALL input paths**: `fresh_draws_dir` routes through
  `fresh_draws_from_dict`, so directory input gets the same auto-normalization as
  in-memory data; "any bounded scale" now holds everywhere fresh draws enter.
- **Hard errors replace silent filters**: out-of-range calibration files raise (see
  Breaking); loud-by-default hardening throughout the eval-table and OOF paths (see Fixed).
- **Status ladder**: canonical mappings in `cje.diagnostics.gates` —
  `BOUNDARY_CARD_STATUS_TO_STATUS` ({OK: GOOD, CAUTION: WARNING, REFUSE-LEVEL: CRITICAL})
  and `TRANSPORT_STATUS_TO_STATUS` ({PASS: GOOD, WARN: WARNING, FAIL: CRITICAL});
  `SATURATION_CAUTION_THRESHOLD` (0.20) and `TRANSPORT_FAIL_DELTA_THRESHOLD` (0.05) moved
  to `gates.py`.
- **`CalibratedDirectEstimator.fit()` vectorized**: one `predict` call per policy instead
  of per sample (numerically identical; large speedup for big eval sets).
- **Viz layout**: `TransportDiagnostics.plot` and `plot_transport_comparison` moved to
  `cje.visualization.transport` (matplotlib-free until called);
  `from cje.diagnostics import plot_transport_comparison` still works via a lazy re-export.
- **Packaging/tooling**: version 0.5.0; `pandas` removed from dependencies (zero imports
  in the package or tests); `seaborn` removed from the `viz`/`all` extras (zero imports
  anywhere); `watchdog` and `types-PyYAML` removed from dev dependencies (and
  `types-PyYAML` from the pre-commit mypy hook); tests excluded from the wheel
  (`exclude = ["cje/tests", "cje/tests/**/*"]`); `black` dev dependency bumped to `^25.1`
  (matching the pre-commit rev); `setup.py` (advertised a wrong package name/email),
  `MANIFEST.in` (ignored by poetry-core), and `.python-version` (personal pyenv name)
  deleted; `make lint` runs `black --check` (no longer mutates the tree); mypy excludes
  pruned to existing paths; slow-test markers added to the ~27s arena-covariates test and
  eight ~4.5s integration tests, cutting the fast-suite runtime roughly in half.

## 0.4.3

Fixes from a two-agent statistical review of the planning/power code. The core algebra (square-root allocation law, MDE formula, measurement-grid design) was verified correct and is unchanged; these fixes target the constrained/degenerate paths, budget accounting, and the simulation path.

- **Fix `plan_for_mde` missing the target when the m_min floor binds**: the closed-form budget inversion is exact only at the unconstrained optimum. When the implied unconstrained m* fell below `m_min`, the returned plan's MDE could overshoot the target by ~75% while understating the required budget (e.g. target 0.011 → plan MDE 0.0193 at $505 instead of the correct ~$594). The binding case now fixes m = m_min and solves for the n that delivers the residual variance, and every returned plan is verified to achieve `plan.mde ≤ 1.02 × target_mde` (budget bumped minimally on integer-rounding overshoot).
- **Fix budget overrun when `sigma2_cal == 0` exactly**: that branch let n consume the entire budget and then added the m_min oracle cost on top ($5,480 spent on a $5,000 budget). n is now funded from the budget net of the oracle floor. The mirrored `sigma2_eval == 0` and near-degenerate (denom ≈ 0) branches were made symmetric, and `plan_evaluation` now enforces `total_cost ≤ budget` as a hard postcondition.
- **Raise ValueError on infeasible budgets**: when the budget cannot fund the cheapest valid plan (`m_min` oracle labels plus `m_min` surrogate scores, since n ≥ m ≥ m_min), `plan_evaluation` raises with the floor cost stated instead of silently returning a plan costing up to 4.8× the budget. The planning dashboard's cost-sensitivity panel now plots only the feasible portion of each scaled-cost curve accordingly.
- **Refuse degenerate variance models**: `plan_evaluation` raises ValueError when both variance components are zero, and `EvaluationPlan.power_to_detect` raises ValueError (instead of ZeroDivisionError) on a zero-SE plan.
- **Fix `fit_variance_model` recording requested instead of actual (n, m)**: `_measure_variance_direct` clamps allocations when the unlabeled pool is too small for n − m, but the fit recorded the requested sizes. Measurements now use the actual sizes, with a single consolidated warning naming the cause and the number of affected cells.
- **Unify `simulate_variance_model` with the pilot-based path**: the simulation used the pre-0.4.0 pool-based m-grid (at `oracle_fraction=1.0` it recorded (n, m) pairs `analyze_dataset` never actually received) and a copy-pasted NNLS fitter. It now derives the measurement grid via the same shared helper as `fit_variance_model`, supplies judge-only records by stripping labels from the remaining pool (valid because synthetic labeling is random), and calls the shared `_fit_variance_model_from_measurements`.
- **Calibrate the synthetic generator to deliver the requested isotonic R²**: the mixing weight targeted the continuous oracle while labels are binarized at 0.5, attenuating the realized isotonic R² 15–25% below the request (request 0.5 → realized 0.39). The internal mixing weight is now calibrated by bisection against the binarized labels on a large seeded probe sample (realized R² within ±0.02 of the request, deterministic given seed). The binary output contract is unchanged.
- **Disclose two systematic conservatisms**: plan summaries, the planning docstrings, and PLAYBOOK.md now state that MDE assumes independent policies (paired evals on a shared prompt set typically detect smaller differences) and that variance components measured from bootstrap SEs are conservative at small oracle counts — treat planned budgets as upper bounds.
- **Docstring corrections**: `correlation_to_r2(0.7, "monotone")` example corrected to 0.745 (was 0.735) and the "conservative" claim reworded — the midpoint-to-1 heuristic inflates R² for truly linear relationships. Stale sweep runtime estimates ("15–21 minutes") replaced with measured ~25–30 s per R² value, and the synthetic generator's `Var(judge|oracle)` math note fixed (off by the uniform-variance factor 1/12).

## 0.4.2

Docs-only release so the improved quickstart renders on PyPI. No code changes.

- **Quickstart shows partial oracle coverage on the base policy**: the previous example labeled all 10 of `gpt-5.6`'s rows, implying the policy that carries the oracle slice needs complete coverage. It now has 20 responses with labels on only 10 — records with `oracle_label=None` are treated as unlabeled — while `fable-5` remains fully judge-only. The calibrator is fit on whichever rows have labels, pooled across policies; labels are a pooled budget, not a per-row requirement. Output block re-shot from a real run (byte-exact).

## 0.4.1

Docs and UX patch from the post-release review. No estimation behavior changes except the transport-audit CI critical values, two log levels, and one error message.

- **Redesigned the README quickstart around calibration transfer**: the old example labeled 6/8 rows of BOTH policies — teaching the label-under-every-policy anti-pattern CJE exists to remove. The quickstart now shows one policy carrying a 10-label oracle slice while the second policy is judge-only and still gets a calibrated estimate with an honest CI; the interface README's in-memory example matches. Output blocks are pasted from real runs (byte-exact).
- **Fixed the HealthBench link 404** (`/blog/` → `/research/`), absolutized the README's relative image sources and doc links so they render on PyPI, and pointed the `Documentation` project URL at https://cimolabs.com/cje instead of the arXiv paper.
- **Corrected the "t-based CIs" overclaim** in the interface, estimators, and data READMEs: CIs are percentile bootstrap by default; t-based with finite-sample df only under `cluster_robust` inference (the `degrees_of_freedom` metadata only exists there).
- **Documented the 0.3.x escape hatch's Python ceiling**: every "pin `cje-eval==0.3.*`" pointer (README, `analyze_dataset` and estimator migration errors) now notes it requires Python <=3.12 — on 3.13 use a 3.12 env for OPE. The verbatim migration-error pins in `test_migration_errors.py` are updated to match.
- **Docs accuracy sweep**: estimators README no longer claims NaN estimates for small oracle slices (actual behavior: 4–9 labels reduce the fold count with a warning; <4 raises); tests README updated to the real file tree (11 missing files added), the `>=3.9,<3.14` Python window, and real test counts; deduped the doubled 0.4.0 planning-grid bullet in this changelog; PLAYBOOK's `n_replicates=150` example is labeled slow/production-grade (default 5 runs in ~30s).
- **Notebooks install the viz extra**: `cje_core_demo.ipynb` and `cje_planning.ipynb` now `pip install "cje-eval[viz]"` — both notebooks plot, and the bare install left Colab users with an ImportError at the first chart.
- **CLI/logging polish**: the `--estimator-config` help example is now `'{"n_bootstrap": 4000}'` (the old `'{"n_folds": 10}'` crashed — no such kwarg); the too-few-oracle-labels calibration error tells you to add `oracle_label` values to more samples (>=10 pooled) instead of recommending an `n_folds` parameter the interface doesn't expose; per-replicate bootstrap calibration fits log at DEBUG instead of INFO, eliminating a ~4k-line "CV Calibration complete" stderr flood at `n_bootstrap=2000` (the one-time full-data fit logs keep INFO).
- **Transport audit CIs use t critical values** (df = n_probe − 1) instead of z (1.96) — slightly wider at the recommended probe sizes (40–60 rows), restoring the advertised 5% false-alarm rate; verdicts near the boundary may flip from FAIL to PASS. `audit_transportability` and the array-API `transport_audit` accept `alpha` (default 0.05). Docs now state that per-decile residuals are display-only (4–6 rows per bin at recommended probe sizes — never gate on them) and that K-policy audits at per-test α inflate the family-wise false-alarm rate (BH correction is a planned option, not implemented). Regression tests pin the CI to scipy's one-sample t interval and a boundary case where the z verdict flips.
- **Removed OPE-era leftovers**: `.env.example` (all five API keys were dead — the library makes no network calls), `cje/tests/data/create_test_data.py` and its five orphaned logged-data fixtures (zero references; the OpenCompass fixtures stay), and the unexported `validate_fresh_draws`/`create_synthetic_fresh_draws` helpers in `fresh_draws.py` (both consumed importance weights; zero callers). `boundary_card`'s docstrings and the diagnostics README no longer describe the optional estimator-gap signal in terms of removed estimators — it is a cross-estimator signal the 0.4.x pipeline never computes.

## 0.4.0

**BREAKING — CJE 0.4.0 is Direct-mode only.** The library now does one thing: calibrated evaluation of LLM policies from judge-scored fresh draws, with audits that refuse unsupported claims. The off-policy (IPS/DR) machinery — which requires teacher-forced logprobs no realistic user has, and which the paper's own results show mostly failing for LLM policies (target-typicality coverage 0.19–0.49 on realistic policy pairs even when ESS looked healthy; the best doubly-robust stack merely matched Direct mode's RMSE at ~12× the compute) — is removed. The core library drops from ~28.1k to ~13.5k lines. **OPE workflows: pin `pip install "cje-eval==0.3.*"`** (frozen on the `0.3.x` maintenance branch; docs and the OPE notebook live at the `v0.3.0` tag). Logged data with `judge_score` + `oracle_label` still works in 0.4.0 as the calibration source via `calibration_data_path`. Every removed entry point raises a migration error saying exactly this.

- **Removed the off-policy estimators**: `CalibratedIPS`, `DRCPOEstimator`, `MRDREstimator`, `TMLEEstimator`, `StackedDREstimator`, and the outcome models. `estimator=` names `calibrated-ips`, `raw-ips`, `dr-cpo`, `mrdr`, `tmle`, `stacked-dr` now raise a migration error pointing at the 0.3.x releases.
- **Removed `logged_data_path` and OPE mode routing**: `analyze_dataset` is Direct-only; passing `logged_data_path` raises a migration error. Logged data with judge scores and oracle labels still works for calibration via `calibration_data_path`.
- **Removed teacher forcing** (`cje.teacher_forcing`) and the `teacher-forcing` extra: no logprob computation ships with the library. Logprob fields in input data are ignored.
- **Removed `PrecomputedSampler`** and the sampler dependency in the estimator base class.
- **Removed the OPE weight/overlap diagnostics**: weight ESS/tail-index computation, TTC and CLE diagnostics, judge-space Bhattacharyya overlap gates, weight/DR dashboards, and the extreme-weights analysis. The Direct-relevant diagnostics (transportability audits, coverage badge/boundary cards, cluster bootstrap, planning) survive.
- **Removed weight-stabilization (SIMCal) and oracle-slice calibration**; judge→oracle reward calibration is unchanged.
- **Removed the Hydra entry point** and the `hydra` extra, the auto mode detection, and `cje.research`.
- **Collapsed the interface to the single Direct flow, with exact migration errors**: `AnalysisService.run()` is one pipeline (validate config → load draws → resolve calibration source → calibrate → estimate → denormalize → metadata); result metadata keeps the `mode`/`mode_selection` keys for 0.3.0-output consumers (reason: "Direct mode is the only mode in 0.4.x"). `cje analyze PATH` now takes fresh draws — a directory of per-policy response files or a single JSONL file with a `target_policy` field per record — instead of the logged-dataset positional; `--fresh-draws-dir` is kept as an alias, `--calibration-data` supplies the judge→oracle calibration source (your old logged data works there), and the default estimator is `calibrated-direct`. Logprob fields in fresh-draws inputs are ignored with an INFO note; the reliability-aware best-policy announcement is unchanged. The removed entry points fail with the full migration copy (pinned verbatim by `cje/tests/test_migration_errors.py`): `analyze_dataset(logged_data_path=...)`, the CLI's old logged positional, removed estimator names — including the 0.3.x ghost aliases `oc-dr-cpo`/`tr-cpo`/`tr-cpo-e` — and `cje.advanced.<DeletedOPEClass>` (informative `ImportError`).
- **New array-first API (`cje.array_api`)**: `calibrated_mean_ci(judge_scores, oracle_labels, ...)` is the library's documented bottom layer — a ppi_py-style primitive that takes plain numpy arrays (judge scores plus a partially-labeled oracle slice; default mask `~np.isnan(oracle_labels)`, optional boolean `oracle_mask`, `cluster_ids`, and `covariates` for two-stage calibration) and returns a `CalibratedMeanResult` (estimate, se, ci, n, n_oracle, method, the fitted calibrator, and diagnostics including the coverage badge vs the calibrator's oracle S-range). It wraps the exact `CalibratedDirectEstimator` internals with no new statistics: `inference="bootstrap"` runs the cluster bootstrap with calibrator refit (percentile CI), `"cluster_robust"` runs CRV1 SEs augmented with the oracle-jackknife variance (t-based CI), and `"auto"` follows the estimator's coupling rule (the oracle slice lives inside the evaluation sample, so it resolves to bootstrap). Equivalence with `CalibratedDirectEstimator` on the arena sample is pinned to numerical identity for both inference methods by the new `cje/tests/test_array_api.py`, alongside mask-vs-NaN equivalence, seed determinism, and loud input validation. `transport_audit(judge_scores, oracle_labels, calibrator)` is the matching array-first wrapper around `audit_transportability` (NaN probe labels dropped). Both functions and `CalibratedMeanResult` are exported from `cje`; multi-policy paired comparisons remain `analyze_dataset`'s job.
- **Boundary gate wired into Direct mode**: `JudgeCalibrator` now records its oracle-slice judge-score and reward support at fit time (`oracle_s_range`/`oracle_reward_range`), and `CalibratedDirectEstimator.estimate()` computes the paper's per-policy coverage badge (`boundary_card`) against it — 0.3.x computed boundary cards only in CalibratedIPS, so a DM-only library would have shipped no coverage badge at all. Cards are attached to `diagnostics.boundary_cards` and `result.metadata["boundary_cards"]`; at ≥ 5% out-of-range judge mass (`OUT_OF_RANGE_REFUSE_THRESHOLD`) the estimator warns loudly, sets that policy's status to CRITICAL, and flags it in `result.metadata["reliability_gates"]` (`refuse_level_claims`), so the CLI's reliability-aware trophy demotes boundary-violating winners end-to-end.
- **`DirectDiagnostics` replaces the OPE diagnostics classes**: the new slim dataclass carries estimates, per-policy statuses, coverage badges (`boundary_cards`), and calibration quality — and drops the weight fields Direct mode used to fill with hardcoded fakes (`weight_ess=1.0`, per-policy ESS/max-weight of 1.0, tail indices, Hellinger/TTC/A_B). `IPSDiagnostics` survives as a deprecated alias of `DirectDiagnostics` (removed in 0.5.0); `DRDiagnostics`, `CJEDiagnostics`, `GateState`, the ESS ladder (`ess_status` and thresholds), and the weight-summary/DR display tables are deleted with their consumers.
- **Sampler-free estimator base class**: `BaseCJEEstimator.__init__` now takes `target_policies` as its first (required) argument; the deprecated `sampler` placeholder, the importance-weight cache (`get_weights`), and the DR-estimator probe are gone. `_apply_oua_jackknife` reads oracle coverage from the reward calibrator only.
- **Direct-mode fast layer in the Monte Carlo coverage harness**: the fast (CI) layer of `test_mc_coverage.py` covered only the removed OPE estimators, which would have left 0.4.0 without its inference regression guard. It now runs `CalibratedDirectEstimator` (cluster-robust inference, R=40, n=800): point-estimate unbiasedness against the DGP's known truth, reported-SE vs empirical-SD in [0.7, 1.3] at 100% oracle coverage, a not-understated bound (≥ 0.7) at 25% coverage, and a deterministic boundary-card regression (cards appear in results and fire on out-of-range judge scores). The boundary-card cases from the retired `test_refusal_gates.py` are ported to the new `test_direct_diagnostics.py`, which also pins the `IPSDiagnostics is DirectDiagnostics` alias, the `reliability_gates`/`boundary_cards` metadata contract, and the CLI trophy demotion for a boundary-violating argmax.
- **Fixed `cje validate` false-failing ALL valid data; redesigned validation for Direct mode**: since the 0.2.x era, `cje validate` round-tripped records through the Dataset model before validating — the round-trip regenerated `prompt_id`s and relocated judge/oracle fields, so every valid file reported "Missing required field: prompt_id" / "No evaluation field found", and fresh-draws files (no `target_policy_logprobs`) crashed outright. The command now validates the RAW parsed JSONL: it accepts a fresh-draws directory (every discovered per-policy file is validated, with per-policy sample + oracle counts reported) or a single JSONL file, and exits 0 on valid data — verified on the bundled `examples/arena_sample` fresh draws. A logged-style file with judge + oracle pairs but no `target_policy` validates as a calibration source (the output says to pass it via `--calibration-data`). `validate_cje_data` is replaced by `validate_direct_data(records, judge_field, oracle_field)`, which checks raw dicts with the leading-window scan (min(100, max(10, n // 10))): `prompt_id` present, numeric judge scores (top level or metadata), oracle-label count ladders (0 or <10 labels is an issue; 10-49 an informational note) pooled across policies, and per-policy consistency when `target_policy` is present. There are NO logprob checks — logprob fields earn only the informational note "logprob fields present and ignored (Direct mode)" (entries prefixed `Note:` never affect validity).
- **Loud fresh-draws loading + an actionable viz hint**: `FreshDrawLoader.load_from_jsonl` used to skip invalid lines with a `logger.warning` nobody reads, silently shrinking the dataset — it now raises `ValueError` with file + line context (mirroring `load_fresh_draws_auto`); blank/whitespace-only lines are skipped, not errors. `import cje` no longer imports the visualization package eagerly, so the 0.3.x import-time `ImportWarning` on non-viz installs is gone; `plot_policy_estimates`/`plot_calibration_comparison`/`plot_planning_dashboard` resolve lazily via a module `__getattr__`, and accessing them without matplotlib raises `ImportError: <name> requires the viz extra. Install with: pip install "cje-eval[viz]"` instead of an `AttributeError` (same hint from `cje.visualization` and `cje.advanced`).
- **Fixed the calibration-data-only NaN gap (pre-existing) and the never-populated calibration diagnostics**: with `calibration_data_path` only and NO oracle labels in the fresh draws, the default bootstrap inference built its evaluation table from the label-free draws — the calibrator refit failed, every replicate was skipped below `min_oracle_per_replicate`, and NaN estimates came back quietly. `CalibratedDirectEstimator` now detects zero eval-oracle rows before dispatching and falls back to cluster-robust SEs with the oracle jackknife, with a loud warning and the downgrade recorded in `metadata["inference"]` (`requested_method`/`fallback_reason`). The fallback is the statistically correct SE there, not an approximation: with a separate calibration source and label-free draws, calibration and evaluation are independent, so the calibration/evaluation covariance the bootstrap exists to capture is exactly zero and the additive decomposition (cluster-robust eval variance + jackknife calibration variance) is exact. Relatedly, the 100%-oracle-coverage OUA skip no longer fires in this scenario (new `_oracle_coverage_for_oua` hook): the calibrator's coverage describes its own — typically fully labeled — calibration file, not the label-free eval set, so skipping would have silently dropped the calibration uncertainty the fallback promises; the skip still applies when the labels live in the evaluation data itself. Also fixed: `_build_diagnostics` guarded on a `get_calibration_info` method `JudgeCalibrator` never implemented, leaving `calibration_rmse`/`calibration_coverage`/`n_oracle_labels` always None — the calibrator now records its fit-time metrics (RMSE, coverage@0.1, oracle count, OOF variants after `fit_cv`) and exposes them via `get_calibration_info()`, so Direct diagnostics finally report calibration quality.
- **Minimal judge+oracle calibration files load**: the documented migration path — pass your logged data *or a minimal `{prompt_id, judge_score, oracle_label}` file* as `calibration_data_path` — used to crash for files without logprob fields (`target_policies` 'too_short' from the Dataset model; records without `prompt`/`response` skipped wholesale) even though `cje validate` blessed them as a calibration source. `DatasetLoader` now defaults the text fields to "" and `Dataset.target_policies` accepts an empty list; genuinely invalid records still fail loudly.
- **Fixed planning measurement-grid construction for large oracle pools**: `fit_variance_model` derived its calibration levels as fractions of the *full* oracle pool, so a pilot with many labels relative to `n_grid` (e.g. 480 labels with `n_grid=[100, 200]` → m ∈ {120, 240}) produced m values that exceeded most n; the `m < n` filter then collapsed the grid below 2 unique values per dimension and every planning run raised "Grid has insufficient variation" (broken since ≤0.2.25). The m levels now derive from the grid's own scale — `n_ref = min(max(n_grid), n_oracle_available)` — capped at 90% of `min(n_grid)`, so every n retains every m level and the design stays fully orthogonal. The insufficient-variation message prints sorted lists instead of raw set literals. NNLS/variance-model math untouched. The five slow planning tests pass again, plus new fast grid-construction unit tests.
- **Packaging**: version 0.4.0. Removed dependencies: `python-dotenv` (unused) and the teacher-forcing/hydra stacks (`transformers`, `fireworks-ai`, `hydra-core`, `omegaconf`) along with their extras and the orphaned `cje/conf/` Hydra estimator YAMLs (they configured deleted OPE estimators) — the only extras are now `viz` and `all`, both `[matplotlib, seaborn]`. `cje.__version__` is single-sourced (the adjacent `pyproject.toml` in source checkouts, the cje-eval distribution metadata when installed) instead of a hardcoded constant that had drifted. Python window widened to `>=3.9,<3.14` and numpy to `>=1.26,<3.0` — the fast suite is green on Python 3.13 with numpy 2.5 (no code changes needed). CI now tests a Python matrix (3.9/3.10/3.12/3.13) instead of 3.10 only. PyPI description/keywords no longer advertise off-policy estimation. Docs rewritten for the one-mode story: new root README (quickstart shows a real Direct-mode refusal; array-API section; OPE routing points at 0.3.x), rewritten module READMEs, PLAYBOOK scrubbed of OPE, `cje_core_demo.ipynb` gains a coverage-badge section, and `cje_advanced.ipynb` is a stub pointing at the `v0.3.0` tag.

## 0.3.0

Statistical-correctness and honesty release. Reported confidence intervals CHANGE BY DESIGN relative to 0.2.x: wider where oracle-calibration uncertainty was understated (OUA jackknife x K bug), narrower where Monte Carlo variance was double-counted, and several silent fallbacks now fail loudly. See the entries below and PRs #10-#14.

- **Documentation sweep — make every snippet run and every claim match the code**: fixed broken imports/attributes in README snippets (`cluster_bootstrap_direct_with_refit`/`make_calibrator_factory` module path, `TransportDiagnostics.delta_ci` instead of nonexistent `ci_lower`/`ci_upper`, `analyze_dataset` usage example that showed a nonexistent `cluster_id_field`/`var_cluster_robust` API, `fit_and_estimate(compute_diagnostics=...)`, `result.robust_standard_errors`, three snippets with syntax errors); aligned claims with code (two-stage calibration is mean-preserving by construction — no "recentering" step; SimcalConfig docstring defaults include_baseline=False/baseline_shrink=0.0; K=2 SIMCal candidates by default; oracle-label guidance standardized to the paper's 5-25% everywhere); estimators README now recommends Direct mode first with StackedDR as the DR-mode default, matching the paper and root README; root README's tests badge points at the live CI workflow, the not-yet-committed Inspect AI bridge is no longer advertised, and the forest-plot caption scopes its "valid confidence intervals" claim to the checks CJE runs; `analyze_dataset` docstring metadata keys corrected; ghost estimators (`oc-dr-cpo`, `tr-cpo`, `tr-cpo-e`) removed from the interface's mode-inference lists (the factory cannot build them); logprob fields documented as IPS/DR-only (Direct mode needs none); assorted docstring fixes (get_fold example values, detect_analysis_mode 3-tuple, Hellinger relation H=sqrt(1-A), nonexistent paper-section citation, `_harmonize_if_scales` honest no-op docstring); CLI estimate line labels its ± as 1 SE.
- **Add a documentation-snippet test** (`cje/tests/test_doc_snippets.py`): every ```python block in the repo READMEs must compile, and every import in every snippet must resolve (optional-extra imports skip with a note). This immediately caught six additional broken snippets beyond the review's findings.
- **Expose refuse_unreliable end-to-end; stop the CLI crowning gate-flagged policies**: diagnostics/README.md claimed estimators "refuse estimation (return NaN)" automatically while `refuse_unreliable` defaulted to False and the DR/stacked factory builders silently dropped the key. The flag now flows from `analyze_dataset(estimator_config={"refuse_unreliable": True})` to CalibratedIPS, raw-ips, and every DR estimator's internal `ips_estimator` (dr-cpo/mrdr/tmle and stacked-dr components); the README's "Diagnostic Gates" section and design principle #3 now state the real default (warn loudly, estimate anyway; NaN only on request) and document that the Hill tail index is a `weight_status` input, not a NaN-refusal gate. Per-policy gate outcomes are recorded in `result.metadata["reliability_gates"]` (`flagged`/`refused`/`reasons`) regardless of the flag — written by `CalibratedIPS.estimate()` and propagated to the DR family and stacked-dr by the release-respin entry below. The CLI previously printed "🏆 Best policy" from the raw argmax even when that policy was flagged UNRELIABLE (on the bundled arena sample the adversarial 'unhelpful' policy won the trophy with the warning scrolled away): `cje analyze` now consults the reliability gates and per-policy statuses — a flagged argmax prints "⚠️ Best by point estimate: X (UNRELIABLE — see diagnostics)" followed by the best RELIABLE policy when one exists, and all-NaN results say so instead of crowning anything.
- **Release respin — propagate the reliability gates to the DR family and StackedDR; two data-handling fixes**: the gate outcomes above were written only by `CalibratedIPS.estimate()`, so DR results dropped `reliability_gates` and StackedDR built its diagnostics without `status_per_policy` — leaving the CLI's demote-unreliable logic inert on the CLI's own default estimator (verified: a stacked-dr run on a synthetic dataset whose catastrophic-overlap policy wins the argmax crowned it with no warning). DR-CPO/TMLE/MRDR now copy `reliability_gates`, `ttc_diagnostics`, and `boundary_cards` from their internal IPS result into their own metadata; StackedDR copies them from its dr-cpo component (the components share the sampler and weights) and populates `status_per_policy` as the worst per-policy status across components, so the flagged-argmax demotion fires on every estimator surface. Also: fresh-draw calibration pairs are keyed on response identity (`fresh_draws:<policy>:draw<i>`) instead of the constant `fresh_draws` source, so binary/rubric scores no longer collapse distinct policies' draws for one prompt into a single pair (conflict detection still compares source families); and a blank or trailing line in a fresh-draws JSONL is skipped (matching the logged-data loader) instead of crashing the loud parse-error path.
- **Implement the paper's judge-space overlap gate and wire in the coverage badge**: the library graded overlap only via action-space `E[sqrt(w)]` ("good" at 0.50) while the paper gates on the binned judge-space Bhattacharyya affinity A_B >= 0.85; the declared `aessf_sigmaS`/`bc_sigmaS` fields were never populated (CF-bits vestiges) and the README claimed nonexistent "σ(S) floors". New `bhattacharyya_judge_space(...)` computes the paper's binned A_B (fresh-draw S vs logged S when draws are available — DR does this automatically — else the raw-weight-weighted vs unweighted logged-S histogram); `CalibratedIPS` populates `IPSDiagnostics.bc_sigmaS_per_policy` and folds it into statuses via the canonical gates (>= 0.85 pass, < 0.5 severe); `OverlapMetrics.bc_sigmaS`/`aessf_sigmaS` (= A_B², the σ(S) structural ESS ceiling) are populated when judge scores are passed; `hellinger_affinity` is documented as the distinct action-space quantity (unchanged, not silently redefined; the unused `aessf_sigmaS_lcb` field was removed). Separately, `boundary_card` (the paper's REFUSE-LEVEL coverage badge, out-of-range >= 5%) had zero callers and was unexported while `CJEDiagnostics` hardcoded `coverage_risk="low"` so `refuse_level_claims` could never fire: `boundary_card`/`BoundaryCard` are now exported, `CalibratedIPS` computes a per-policy card against the oracle calibration S-range (attached to `diagnostics.boundary_cards` + `result.metadata`, copied into DR diagnostics, loud warning on REFUSE-LEVEL), and `CJEDiagnostics.from_ips_diagnostics` derives `coverage_risk` from the cards (REFUSE-LEVEL => "critical" => `refuse_level_claims=True`; no cards => "unknown", never a hardcoded "low", and `can_make_level_claims` stays False until coverage is actually checked).
- **Compute the paper's TTC gate during estimation**: the paper's headline diagnostic (Target-Typicality Coverage; gate TTC >= 0.70 before trusting logged data) existed as `compute_ttc` but had zero callers in the pipeline AND implemented a different statistic (total sequence surprisal at 0.8 target mass instead of the paper's mean per-token surprisal at q_0.9 — total NLL turns the "typical" region into a short-response region). `compute_ttc`/`compute_cle_diagnostics` now default to `target_typical_mass=0.9` and accept `token_counts` for the per-token construction; `CalibratedIPS` computes TTC per policy at estimation time (using a `response_token_count` metadata field when present, else response length in characters as a documented proxy, recorded in `result.metadata["ttc_diagnostics"]`), populates the new `IPSDiagnostics.ttc_per_policy` field (copied into `DRDiagnostics`, along with the previously dropped per-policy status/tail/Hellinger fields), folds TTC into `weight_status`/`status_per_policy` via the canonical gates (WARNING < 0.70, CRITICAL < 0.30), warns loudly when the gate fails, and surfaces "Worst TTC" in `summary()`, `validate()`, and CSV export. Fixed the `CLEDiagnostics` docstring claiming "alpha ≈ 0.8 by construction" and the mislabeling of `E[sqrt(w)]` as a "surrogate space" quantity.
- **One canonical ESS ladder + honest tail-index failures**: ESS thresholds were mutually inconsistent across six surfaces (weights.py 0.01/0.1, the CalibratedIPS refusal gate 0.30, display.py 0.5/0.2, weight dashboards 0.5/0.2/0.1, and two contradictory ladders inside diagnostics/README.md) — a policy at ESS 0.25 could read GOOD, "UNRELIABLE ESTIMATE", and "Good — usable with caution" in the same run. All surfaces now import one ladder from the new `cje/diagnostics/gates.py` (`ess_status`: >= 0.30 GOOD — the paper's ship-gate — / >= 0.10 WARNING / else CRITICAL), which also centralizes the TTC, judge-space Bhattacharyya, tail-index, and coverage-badge thresholds. `hill_tail_index` now returns NaN on estimation failure (too few samples, >~95% exact-zero weights, numerical issues) instead of +inf, which every downstream check previously read as the healthiest possible tail; +inf is reserved for genuinely uniform tails. NaN tails are treated as *unknown* downstream (`tail_status` escalates to WARNING when ESS is also below the ship-gate; `worst_tail_index` no longer launders failures through `min(..., default=inf)`; `validate()` reports the failure; `analyze_diagnostics` counts `tail_unknown` separately from `heavy_tail`; display helper renders "n/a"). Regression tests in `cje/tests/test_refusal_gates.py`.
- **Keep every oracle (judge, oracle) pair when combining sources**: `_combine_oracle_sources` used to dedupe by prompt_id alone, so K policies' fresh-draw labels for the same prompt collapsed to the last-iterated policy's pair while `n_from_fresh` counted every overwrite. Oracle labels attach to responses, not prompts: all pairs now enter calibration (only true duplicates — same source + prompt + identical judge & oracle values — are deduped), per-source counts reflect what actually enters, the cross-source conflict warning fires unconditionally, and the obsolete `priority_order` metadata key is gone. Also fixed `CalibratedIPS.fit`'s duplicate-prompt_id branch, where an unbound `ds_idx` raised an `UnboundLocalError` that a blanket except swallowed — silently skipping the fold-based OOF fallback it was supposed to fall through to.
- **Fix calibration misalignment and fabricated fallbacks**: integer (index) `oracle_mask` inputs to `JudgeCalibrator.fit_transform`/`fit_cv` are now argsorted with oracle labels reordered identically (unsorted indices used to silently misalign every (score, label) pair; verified RMSE 0.032 → 0.302) and duplicate indices are rejected; `predict_oof` raises for fold ids without a fitted model instead of zero-filling predictions; `FlexibleCalibrator` raises `RuntimeError` instead of fabricating constant-0.5 or mean-of-judge-score rewards when no models are fitted; and monotone calibration warns loudly when the fitted mapping collapses to a constant while oracle labels vary (anti-correlated/inverted judge scale), which previously erased all policy differences silently.
- **Harden data loading and validation against silent corruption**: `Sample` now rejects NaN/±inf logprobs (previously they passed validation and silently zeroed or exploded importance weights; use `None` for missing); `load_fresh_draws_auto` propagates per-record parse errors with file/line context instead of swallowing them and misreporting `FileNotFoundError`; `DatasetLoader` no longer hash-replaces falsy-but-valid prompt_ids (0, "") and coerces integer ids via `str()` (matching fresh-draw loading so joins work), replaces `print()` skips with counted `logger.warning`s and raises when every record was skipped; `validate_cje_data` scans the reward field over the same window as judge/oracle checks (was: only `data[0]`) and reports the missing fraction; `add_rewards_to_existing_data` keys the judge-score collection and reward join on record index so duplicate prompt_ids each get f(their own judge score) instead of all inheriting the last record's reward.
- **Fail loudly on silent interface downgrades**: `analyze_dataset` now raises when `fresh_draws_data` is combined with `logged_data_path` (the in-memory draws were silently ignored — no DR, metadata claimed `has_fresh_draws=False`); auto mode raises `FileNotFoundError` when `fresh_draws_dir` does not exist instead of silently downgrading DR→IPS; and zero-oracle Direct runs emit a prominent warning and are labeled `method="naive_direct"` instead of `"calibrated_direct"` (uncalibrated judge-score means were previously indistinguishable from calibrated results).
- **Fix CalibratedIPS influence function understating the SE ~2x**: (a) the Hajek ratio IF included an extra `−ψ(w−mean_w)` term that double-counted the ratio-denominator correction (the delta method gives `φ = w(R−ψ)/mean_w`); (b) at 100% oracle coverage the IF was built from smoothed OOF calibrator predictions while the estimate consumed raw oracle labels, deleting the reward-noise term from the variance. Discovered by the new Monte Carlo coverage harness (reported-SE/empirical-SD ratio was 0.44-0.63 at full oracle coverage; now ~1.0).
- **Add a Monte Carlo ground-truth coverage harness** (`cje/tests/test_mc_coverage.py`): synthetic DGP with a known policy value; fast CI layer asserts point-estimate bias and reported-SE-vs-empirical-SD bands for calibrated-ips and dr-cpo (catching any resurgence of the OUA ×K, MC double-count, or IF-formula bugs), plus a slow 300-replicate 95% CI coverage layer across direct/calibrated-ips/dr-cpo/tmle/stacked-dr.
- **Unify DR-family standard errors and stop double-counting Monte Carlo variance**:
  - DR-CPO no longer adds a separate fresh-draw MC variance term to its SE. The influence functions are built from per-prompt means of the fresh-draw predictions, so the (cluster-robust) IF variance already contains the within-prompt MC noise; re-adding `mc_var` in quadrature inflated SEs by up to ~sqrt(2)x when M=1. MC numbers remain available as diagnostics in `metadata["mc_variance_diagnostics"]` (per-prompt variances now use ddof=1). Reported CIs narrow by design.
  - TMLE and MRDR previously reported naive IID SEs (`np.std/sqrt(n)`) with no cluster-robust correction and no `degrees_of_freedom` metadata (so their CIs silently used z instead of t) — a different basis from DR-CPO. All three DR estimators now share one SE helper (`DREstimator._compute_policy_se`): cluster-robust IF SE on outcome folds + delete-one-fold oracle-jackknife variance (added exactly once; `_apply_oua_jackknife` no longer re-adds it), with t-based df metadata and a per-policy SE decomposition in `metadata["se_components"]`.
  - StackedDR: removed the MC-aware rank-1 term from the weight objective and the `mc_var` composition from the stacked SE. Only dr-cpo ever reported MC diagnostics, so the penalty asymmetrically inflated dr-cpo's diagonal in the weight QP and tilted weights toward tmle/mrdr for reasons unrelated to efficiency; the stacked IF already contains the MC noise. `include_mc_in_objective`/`mc_lambda` kwargs are accepted with a `DeprecationWarning` and ignored. Aggregated MC variance is diagnostics-only.
  - `compute_robust_inference` (public diagnostics API): bootstrap/cluster CIs were centered at ~0 (mean-centered influence functions, returned unshifted) and never contained the estimate; they are now re-centered on each point estimate. The raw `data=` path used a constant placeholder statistic (SE ~1e-16, zero-width CI, p=0.0) and now raises `ValueError` directing users to pass `influence_functions`.
  - Regression tests in `cje/tests/test_inference_unification.py` pin: exact SE composition (IF + oracle only) with MC as metadata; all three DR estimators routing through the shared helper with t-based df; cluster-robust (not naive) IF SEs; equal stacking weights for identical IFs regardless of reported MC diagnostics; and CI-contains-estimate for every `compute_robust_inference` method.
- **Fix OUA jackknife variance understated by a factor of K** in `base_estimator._apply_oua_jackknife` and `stacking._apply_stacked_oua` (mean over folds instead of the delete-one-fold jackknife sum, paper Alg. 6). With the default K=5, the calibration-uncertainty contribution to reported standard errors was ~2.24x too small for calibrated-ips, calibrated direct (jackknife path), TMLE, MRDR, and stacked-dr. All OUA sites now share one `oracle_jackknife_variance()` helper. Reported CIs widen by design.
- **Fix `calibration_data_path` replacing the evaluation dataset**: in IPS/DR mode the estimator was built from the calibration (or combined-oracle) pool — whose fabricated logprobs made every policy's estimate identical with a perfect ESS — instead of the logged data. The calibration pool is now used only to fit the calibrator, whose rewards are applied to the logged evaluation dataset before estimation. Regression tests pin distinct per-policy estimates and logged-length influence functions.
- **Fix TMLE collapsing to the untargeted plug-in**: the fluctuation was solved on logged data but never propagated to fresh draws, so the solved score equation cancelled the IPS correction exactly and `TMLEEstimator` returned the direct-method plug-in with a DR-type SE (no double robustness). The targeting step now uses a score-indexed clever covariate h(S)=E[w|S] (fit per fold; exact for S-calibrated weights) and applies the targeted outcome model to fresh draws per draw. Regression tests pin double robustness under deliberate outcome-model misspecification and first-order agreement with DR-CPO.
- **Fix OUA jackknife predictions for two-stage calibrators**: leave-one-fold reward predictions in `CalibratedIPS`, `DREstimator`, and `CalibratedDirectEstimator` fed raw judge scores to per-fold isotonic models that expect the ECDF rank index, corrupting jackknife replicates whenever `two_stage` calibration was active (auto-selectable by default; always active with covariates). All jackknife paths now route through `reward_calibrator.predict_oof(...)`, and `CalibratedIPS` gained covariate support in its jackknife.
- Fix the README and interface-README Quick Start examples, which crashed verbatim because they provided fewer than the 10 oracle labels required by 5-fold cross-fitted calibration; document the 10-label minimum next to the labeling guidance.
- Reduce calibration folds gracefully (with a warning) in Direct mode when 4-9 oracle labels are available instead of failing; below 4 labels, the calibration error now says exactly how to fix it.
- Handle degenerate fold assignments in FlexibleCalibrator (all oracle samples hashed into one fold) by falling back to fitting on all oracle samples for that fold.
- Reduce full-data calibration folds for small oracle slices in cluster-bootstrap inference so Direct-mode point estimates no longer come back NaN with fewer than 10 labels.

## 0.2.25

- Remove the experimental multi-policy EIF implementation and standardize Direct-mode bootstrap on per-policy residual correction.
- Keep a temporary compatibility shim so legacy `use_multipolicy_eif=False` configs warn and are ignored, while `True` now fails fast with a clear error.
- Remove stale docs and tests for the retired multi-policy EIF path.

## 0.2.24

- Speed up planning variance fitting by using a lighter internal bootstrap during repeated measurement loops.
- Fix `fit_variance_model(...)` so `oracle_fraction_grid` actually controls the calibration grid.
- Make notebook tests execute the local checkout rather than reinstalling a published package inside the test kernel.
- Validate the planning workflow, planning notebook, simulation planning suite, and packaged wheel before release prep.

## 0.2.x before 0.2.24 (historical note)

Releases v0.2.0 through v0.2.23 predate this changelog and have no entries; see git tags and the GitHub release history.
