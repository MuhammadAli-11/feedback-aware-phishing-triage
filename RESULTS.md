# Completed experiments and limitations

These are controlled calculations and exploratory replays. Full repeated-queue trajectories, the score sensitivity sweep and the 2,000-replicate uncertainty study have not yet been run. Do not infer practical effectiveness from the optimization results.

## Which constraints matter?

In the illustrative 500-slot problem, nature fixes an unknown overlap before any sampling or randomization. The loss is the expected shortfall in positives versus the best **static group ranking** at that overlap. Each row below uses the same total number of reviews.

| Allowed feedback | Worst expected shortfall | Interpretation |
|---|---:|---|
| No reports | 14.89857 | Best fixed lottery over group allocations |
| One batch of ten | 2.76243 | Best continuation after ten purchases |
| One batch of nine | 2.48619 | Best deterministic audit size from 0 through 73 |
| Random size at most ten | 2.40080 | Jointly optimized size and response |
| Sequential, at most ten observations | 2.28956 | Can decide after each observation, then commit |
| Sequential, up to 73 observations | 1.63049 | More immediate feedback can help further |

The optimal ten-capped size lottery assigns about 15.56%, 68.68% and 15.76% to 6, 9 and 10. Its mean audit size is 8.69. Its worst regret also matches the unrestricted size lottery. The ten-capped sequential solution improves by another 0.11124 expected cases, but needs rapid returns after each review. A batch of ten and ten sequential rounds have different latency. The largest numerical primal–dual gap among the reported lottery and stopping solutions is below 8 × 10⁻⁹.

[Stopping calculations](evidence/stopping_summary.csv) · [Size lotteries](evidence/lottery_summary.csv) · [All fixed sizes](evidence/lottery_sizes.csv)

## A reversal that is initially useless

For the constructed 36-item case, the best group changes with the hidden count. The static minimax loss is 1. Perfect feedback after either one or two initial reviews leaves this value unchanged. Three reviews reduce it to 43/44. The best rule buys more double flags after two successes and stops after three. Positive reviews consume the limited supply. The [derivation](THEORY.md) gives the exact endpoint weights and losses. The practical shrinkage rule is monotone and cannot express this response.

The [capacity grid](evidence/moment_verification.csv) checked 11,828 noiseless cases with exact rational arithmetic and 238 sampled noisy or clean LPs. A separate [four-group test](evidence/four_summary.csv) checked 500 random tables. The certificate applied on 438 and the LP agreed on all 438, including 56 equality cases. The other 62 had an affine reference. A deliberately tiny positive control fell below numerical resolution as intended. On 48 stress settings formed from four aggregate data tables, the certificate predicted 10 equalities and 38 improvements versus the same forced purchases. These 48 share upstream records and condition on true margins.

## What actually happened in the released predictions?

Each cell in this table uses ten early double flags within 500 reviews. The historical rates came from a separate half of the parents. All possible early hit counts were integrated out for each table. The 20 half-splits overlap. Rewrites use 200 variant draws per split. The first two columns are average expected positives per queue. The last three columns explain the effect. Rounding can affect sums.

| Mode and intake | Frozen | Updated | Probability of action change | Reranking | Depletion cost | Net change |
|---|---:|---:|---:|---:|---:|---:|
| Basic, originals | 482.830 | 482.757 | 0.727% | −0.07163 | 0.00180 | −0.07343 |
| Basic, rewrites | 478.622 | 478.384 | 0.581% | −0.23461 | 0.00269 | −0.23730 |
| Full, originals | 484.136 | 484.106 | 0.373% | −0.02925 | 0.00062 | −0.02987 |
| Full, rewrites | 486.679 | 486.631 | 0.202% | −0.04757 | 0.00073 | −0.04830 |

The first ten already fit the frozen allocation, so forcing them costs zero here. On the originals the frozen ranking already obtains the best static group yield. On rewrites the average room for a better static ranking is only 0.092 and 0.024 cases. Updates rarely change a decision. When they do, the weighted reranking term explains most of the loss. Depletion is real but small here. This evidence does not support a general gain from updating.

The earlier one-sample-per-audit study produced slightly different estimates. [Conditional integration](evidence/replay_summary.csv) removes the audit-draw noise for the same splits and variant draws. It leaves the uncertainty in the queue and historical estimates.

## A distinct failure under score transfer

For the generated-data models on the validation template set, the historical 01 priority is 0.84. The realized 01 group has only 6 positives in 64. The initial 11 reviews update only 11. In about 88.4% of audits the remaining plan changes, often favoring the stale 01 estimate. Expected positives fall from 92.56 to 71.65 at 200 slots. The allocation change costs 20.88 and depletion costs 0.0275. Simple word-score ranking selects 146 using richer information. This is a second failure mode, despite frequent action changes.

One counterpoint is TREC-05. For the Seed-trained pair the update gains 91.30 expected spam positives in 3,222 slots, while for the Gen-trained pair it loses 220.62. The better Seed-trained update still trails the single character score at 1,199. Treat these as post hoc diagnostics with a different label definition.

[All 322 exploratory score settings](evidence/score_effects.csv) · [Continuous score baselines](evidence/score_controls.csv)

## Repeated queues

The full run used 11 policies, five change schedules, two delays and two report error rates. Each condition has 512 trajectories of 48 queues. That gives 491,520 simulated queue instances across conditions, with pairing across policies and timing settings. Each queue contains 50,000 items, of which the policy reviews 500.

![Feedback under five controlled changes](evidence/drift.png)

Here are the post-change results for the discounted policy that buys ten double flags. The comparator freezes the original ranking. Labels are immediate and accurate. The paired percentile ranges use 20,000 resamples of whole simulation trajectories from the second GPU run. They quantify Monte Carlo variation for the specified schedules. They say nothing about the sampling of real organizations.

| Change | Mean gain over frozen | Paired 95% range | Gain over identical history with current reports withheld |
|---|---:|---:|---:|
| Stable | −1.617 | −1.642 to −1.591 | 0.000 |
| Abrupt rise | +31.715 | 31.651 to 31.778 | +0.721 |
| Gradual rise | +22.212 | 22.146 to 22.278 | +0.258 |
| Abrupt fall | +8.370 | 8.321 to 8.420 | +0.268 |
| More false flags from the second detector | +24.794 | 24.701 to 24.887 | −0.061 |

The primary result combines several mechanisms. After the abrupt rise the historical policy selected 118.43 positives per queue. Spending ten slots on double flags and ignoring their labels yielded another 4.47. Using only current reports added 31.25 relative to frozen. With discounted history and current feedback the gain reached 31.71. With the same learned history and the current reports hidden, the policy lost only 0.72 relative to the fully updated version. The last comparison isolates the immediate effect at the observed histories. It cannot estimate the outcome of running a different policy throughout.

Delay by two queues reduced the primary gain from 31.71 to 30.11. When only the number of false flags rose, symmetric 10% errors reduced the immediate-feedback gain from 24.79 to 0.37. This case demonstrates sensitivity to unreliable labels. Stable queues expose the steady cost of mandatory exploration.

[All policies and settings](evidence/streams_summary.csv) · [Queue-level means](evidence/streams_queues.csv) · [Paired effects](evidence/gpu/202704/paired.csv)

## Resampling the empirical evidence

For split 0 of the original/rewrite study, the paired 2.5th to 97.5th percentile ranges of the **difference between rewrite and original feedback effects** were −0.482 to +0.002 for Basic and −0.426 to +0.002 for Full. Both include zero. The held-out parents are paired, with one randomly selected rewrite per parent per replicate. These results do not establish a systematic difference by variant. They also do not form intervals for the average across the 20 overlapping splits.

For the Gen-trained pair on the 2,000-item validation set, the effect of updating relative to frozen was −20.91 expected positives. The cluster bootstrap ranged from −46.53 to −0.21 across 2,000 replicates. For the Seed-trained pair, −0.47 had a much wider range of −32.18 to +7.42. The template grouping leaves only 145 held-out clusters. Score ties and hard cutoffs can produce highly skewed or degenerate ranges. These remain exploratory sensitivity estimates.

[Paired parent resampling](evidence/parent_intervals.csv) · [Cluster resampling](evidence/cluster_intervals.csv) · [Noise and audit-size comparisons](evidence/moments.csv)

## GPU verification

Two Modal Tesla T4 runs used PyTorch 2.7.1 with CUDA 12.6. Each used 131,072 independently generated audit paths at each of 74 states. Three policies shared each prefix. This is 9,699,328 paths per run. Both runs also generated 20,000 bootstrap weight vectors for 380 paired comparisons. Repeated seeds do not create new empirical observations. The GPU used no empirical data.

The first diagnostic used seven estimated Monte Carlo standard errors plus a numerical tolerance. It flagged five of 222 cells for seed 202703. The first run's local assertion failed after outputs were saved. At extreme states an unlikely branch can be absent throughout the sample, so the empirical variance can be almost zero. The five differences were all below 0.0002 expected cases. No outputs were discarded. The first run was then rechecked with the exact branch variances. The second run used a new seed, 202704, with this variance check specified before the repeat. Its original sample-error diagnostic flagged nine cells.

For every state and rule the verifier computes the mean and variance of the conditional yield by summing the exact without-replacement paths and terminal randomization. Stopping after t reviews gives h plus the expected fallback yield for the unused slots. Commitment gives the entire first group's positive count plus the fallback yield. Subtracting the fallback-only payoff puts this bounded variable in a range of width at most 83. With N simulated paths, variance v and u = log(2 × 222 / 0.01), the conservative two-sided Bernstein tolerance is

    sqrt(2 v u / N) + 2 × 83 × u / (3 N) + 0.0000001.

Both runs were inside this bound for 222 of 222 comparisons. This is a per-run simultaneous numerical diagnostic. The change of test after the first run is exploratory. Independently summed expected yields agreed with the optimizer to within 6 × 10⁻¹⁴ cases. The largest absolute simulation discrepancies were 0.0691 and 0.0654 cases, rounded upward. The independent audit also checked all 24 CPU CSV hashes, the paired means and standard errors, fixed budgets and the zero immediate effect in all delayed shadow controls.

[First run](evidence/gpu/202703/exact_validation.csv) · [Second run](evidence/gpu/202704/exact_validation.csv) · [Independent verifier](gpu/audit.py)

## Scope

All planned computational stages are complete. The favorable synthetic result and the measured near-null outcomes answer different questions. No current-margin guarantee can be assumed in a real queue. A fresh, campaign-separated phishing evaluation with independently adjudicated outcomes and measured analyst latency would be necessary to support a deployment claim.
