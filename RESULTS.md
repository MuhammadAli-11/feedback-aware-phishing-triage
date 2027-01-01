# Preliminary evidence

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

[All exploratory primary score tables and no-report controls](evidence/score_effects.csv) · [Continuous score baselines](evidence/score_controls.csv)

## What could change the conclusion?

A repeatable practical improvement should survive the frozen comparison, identical-purchase control and relevant single-score ranking, with acceptable latency. The pending study varies the timescale and extent of change. New independently labeled data would be needed to claim transport to live phishing queues. The controlled guarantee does not require a favorable empirical result.
