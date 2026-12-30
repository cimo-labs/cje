# How often does a rare failure happen?

Use this when the outcome is yes or no, it is rare, and people can review only some of the rows. The usual case: a scanner or judge flags transcripts for a behavior, and reviewers check some flagged and some unflagged ones. The scanner's own flag rate counts false alarms and misses what it did not catch. A random review inside each group corrects both.

```python
import numpy as np
from cje import stratified_rate_ci

rng = np.random.default_rng(0)

# 2,000 transcripts. The scanner flagged 120. Every transcript gets a row.
flag = np.arange(2000) < 120
truth = np.zeros(2000)
truth[:24] = 1          # flagged and bad
truth[120:136] = 1      # bad, but the scanner missed them

# Review 50 random flagged and 150 random unflagged transcripts.
labels = np.full(2000, np.nan)
for group, reviews in ((flag, 50), (~flag, 150)):
    chosen = rng.choice(np.flatnonzero(group), reviews, replace=False)
    labels[chosen] = truth[chosen]

result = stratified_rate_ci(labels, np.where(flag, "flagged", "not flagged"))
print(result.summary())
```

Pass the unreviewed rows too: they set each group's share. Reviews must be random within a group. Hand-picked transcripts give a wrong rate and nothing in the data shows it.

To compare two models, review each the same way and use `rate_difference_ci(candidate, baseline)`.

## Why not `analyze_dataset`?

`analyze_dataset` and `calibrated_mean_ci` take the margin of error from the variation among the reviewed outcomes. If none of the unflagged reviews turns up a missed case, that variation is zero, though the data still allow a miss rate of a percent or two. The interval is then too narrow. Both now warn when fewer than five reviewed prompts show the rarer outcome where it matters most. When every label agrees, both give what that many identical labels rule out: 20 of 20 passing is 100%, 95% interval 88% to 100%.

In simulations with 2,000 transcripts, 100 flagged and 100 unflagged reviews, 95% intervals covered the true rate this often (1,000 runs each):

| True rate, share the scanner catches | `stratified_rate_ci` | `analyze_dataset` with known review rates |
|---|---|---|
| 2%, 85% | 96% | 91% |
| 2%, 60% | 97% | 75% |
| 0.5%, 60% | 95% | 71% |
| 10%, 85% | 95% | 95% |

For graded outcomes, or yes/no outcomes that are not rare, keep using `analyze_dataset`.

## How to split the reviews

Most of the uncertainty is about what the scanner missed, so put most reviews on unflagged rows. In the 2% case with a scanner that catches 60%, 200 reviews gave an average half-width of 1.7 points when 50 were flagged, and 2.0 points when split evenly. `plan_binary_reviews(objective="mean", ...)` gives a split from your own assumptions ([planning](evaluation-planning.md#plan-reviews-of-a-binary-judge)).

An even split is better for a different question: how accurate the scanner is.

## Method and limits

Each group's reviewed rate is weighted by its share of rows. The interval combines the groups' Jeffreys binomial limits by the MOVER method (Zou and Donner, 2008) and adds the sampling variance of the shares. This is a standard stratified analysis, not a new estimator. In the same simulations it matched a simulated Jeffreys interval in coverage and width.

- One row per independent unit. Several runs of one task are related and the interval does not account for that, so keep one per task.
- Two to five groups with at least 20 reviews each work well. With ten groups of 20, coverage fell to about 90%.
- The target is the rate in the process that produced the rows. For the rate among exactly these rows the interval is a little wide.
- The reviewers' answers count as the truth.
