# Experiment plan and evidence boundaries

Exploratory version 2 · 1 January 2027 · Default master seed 2027

## Decisions made before the expanded runs

The original synthetic example and empirical draws were already known. The moment example was constructed to challenge the hypothesis that rank reversal suffices. The paired decomposition and additional score comparisons were designed after seeing earlier results. The first score diagnostics are exploratory. There is no registration, new independent cohort or analyst study. The primary question is when early labels change a guarantee. The operational check is whether updating a historical ranking improves true discoveries within a fixed quota.

Use the original synthetic counts and the constructed counterexample in THEORY.md. Keep both whichever policies win. Use 10 reviews and prior mass 10 for the primary practical rules. Hold the classifiers and decision thresholds fixed across sources. Do not select an audit size from a target table or tune against the empirical test metric. The exact minimax calculation is a separate information regime.

## A · Controlled mathematical tests

1. For fixed k enumerate every feasible overlap and true hit count. Integrate over the delayed subsample and the error channel. Solve for a continuation probability after each report with one minimax LP. Compute a lower bound by optimizing the response to the dual mixture. Save probabilities as expected additional 11 counts in responses.csv. Include a uniform-overlap Bayesian rule under the same channel. Its mean and worst regret answer different questions.
2. Enumerate all capacities through 11 in the full profile, all feasible consecutive crossing intervals, and timely counts from 1 through the largest integer strictly below the static allocation. Check the moment criterion against the signed endpoint coefficients using rational arithmetic. Use a seeded subset for independent full-state noisy LPs, including an inverted channel. Numerical gaps below tolerance remain unresolved. A mathematical strict gain may be negligible.
3. Optimize a lottery over k chosen after the state is fixed but before sampling. Jointly optimize the probabilities and continuations. Compare the best single k, a lottery capped at ten labels and a sequential stopping policy capped at ten. At that cap, commit to either the remaining 11 group or the fallback without using further reports. Include the unrestricted 73-item stopping benchmark separately. Report the maximum feedback opportunities alongside the common budget. Check attained risks by forward propagation and lower bounds by an independent best response to a state mixture.
4. Compare rational four-cell certificates to independent blind and adaptive LPs. Use fixed controls, 500 seeded random tables, and four released aggregate tables crossed with four first groups and three budgets. Aggregates contain all rewrites and ignore the parent grouping for this stress calculation only. The comparison holds the first group and audit size fixed. It is a retrospective value-of-reports calculation. The 48 conditions share data. State counts and LP tolerances are recorded. Affine-reference exclusions do not count as wins.

## B · Existing predictions with hidden current labels

**Primary practical comparison.** Compare expected true positives from the historical update with a frozen historical ranking in the same queue. Report the effect against identical first purchases with the reports withheld. In empirical replays use uniform ties and rank groups by their historical smoothed rate (positives + 1)/(items + 2). A first purchase of k = 10 in group 11 uses up to the available inventory and budget. Update only that group's priority using (10 times historical rate + reported positives)/(10 + timely reports). Error and delay sensitivities change the report, never the true score.

The selector receives cell sizes, historical rates, the review budget and purchased reports. The evaluator alone receives current labels. It integrates over all possible reports, so no extra audit Monte Carlo is needed. For every result check the identity

    updated − frozen = forced allocation + reranking − depletion.

Report the change probability as well as its average consequence. Net positive yield is necessary for a practical improvement over frozen. A forced allocation can help or hurt under shift. A report can be informative even if it rarely moves an item. The reference is the best static four-group allocation at the realized rates. A continuous score method has more information and can exceed it.

**Paired released flags.** Use 20 seeded half-splits of 3,300 parents. Calibrate on originals for 1,650 parents, test the other 1,650 at 500 reviews. Within a split use one original table and 200 draws of one rewrite per held-out parent for each prompt mode. The two modes share held-out parents. Variant selection is mode-specific. Report averages over draws within split and then equally over splits. Exact integration refers only to the early labels conditional on a table.

For uncertainty, use split 0 fixed in advance of this extension. Resample calibration parents and test parents separately with replacement 2,000 times. Within each replicate a repeated parent shares a variant, and original/rewrite measurements use the same parent weights. Show percentile ranges for each and their paired change. These ranges mix parent and variant variability, conditional on that split. Similar parents can remain dependent. The original 20 overlapping splits are never treated as independent samples.

**Two local classifiers.** Threshold the stored word and character scores at 0.5. Use a floor of 10% of intake as budget (at least one). Calibrate on the training source's calibration set. Cross each training source with Seed, Gen, Val, the three TREC subsets and their pool. Include single scores, score mean, votes and uniform selection. These controls distinguish missing score information from gains due to feedback. Prior splits and fitted models are fixed. Treat TREC labels as a separate spam proxy. Never pool these effects with the phishing target.

Use 2,000 paired cluster resamples for each comparison, independently resampling calibration groups and held-out groups. Keep identical rows in a resampled group together and recompute the fractional budget. The pooled proxy uses an unstratified mixture of its components, so source composition can vary. Do not interpret pooled and subset results as independent. The bootstrap conditions on fitted models and observed group definitions. Percentile ranges can be degenerate or unstable at score ties, and have no guaranteed coverage for these discontinuous decisions. Report raw effects and variation. There is no planned multiple-comparison significance claim.

Secondary one-at-a-time changes include budgets 1, 5, 20 and 30%, the other three first groups, k = 1, 5, 20, 50, timely counts 0, 1, 3, 5, prior mass 1, 50, 100, and symmetric, asymmetric or uninformative errors. Save actual purchases separately from requested k. The matched no-report control must agree with the blind purchase rule in expectation.

## C · Repeated queues

Use 512 synthetic trajectories of 48 queues per setting. Each queue contains 50,000 items with 500 positives and a review quota of 500. Start from an independent fully labeled historical queue with x = 8, except x = 50 for reverse. After the first third maintain the same state, jump 8 to 50, reverse 50 to 8, ramp from 8 to 50 over the middle third, or keep x = 8 while increasing 01 from 1,267 to 3,500 at the expense of 00. The hidden changes preserve intake sizes, prevalence and both detector margins. The visible change adds false positives.

Cross each schedule with immediate feedback or a two-queue delay and symmetric report errors of zero or 10%. Immediate reports inform the remaining allocation, and all purchased reports enter history at the next queue. Delayed reports enter only at the start of t + 2. Each arrival is counted once. Discount retained history by 0.75 per queue and regularize with 10 prior reviews per cell. Pair policies using the same random item order and report errors within each cell. Ties in this simulator use stable cell order.

Eleven policies cover fixed historical and capacity-adjusted rates, a blind and a current-only 11 probe, discounted updating without a forced probe, discounted updating with 11, a one-standard-deviation gate, batch Thompson sampling, a mean-plus-1.96-standard-deviation score, random probes and disagreement probes. The latter two sample ten uniformly from their eligible pools. The Bayesian scores and gate are heuristics under depletion and drift. A shadow control keeps the discounted 11 policy's exact history, withholding only the current probe reports. Budget always includes the probe.

Primary simulated contrast is the post-change difference in hits per queue between discounted 11 and the historical ranking after the hidden upward jump with immediate clean labels. Report the stable cost, reverse direction, gradual and visible schedules and every delay/noise cell. Report the shadow difference to isolate immediate information. Use paired mean differences across independent trajectories for Monte Carlo standard errors. Queues within a trajectory share history. This quantifies simulation noise conditional on the schedule. It provides no uncertainty estimate for real campaigns.

## D · Prospective replication

Before inspecting a fresh evaluation cohort, lock the script hashes, model pair, cutoff, budget, timing, grouping, cohort dates and outcome definition. Train only on records outside both supplied partitions. Use a separately labeled earlier calibration cohort and a later evaluation cohort, with duplicate families excluded across partitions. A submitted CSV cannot prove train/test independence. Record how the scores were obtained. Require one common adjudication policy and blind label collection independent of selection to evaluate counterfactual yield. Do not infer full-table performance from selectively observed reports. Do not use private inbox content here.

Predefine the primary contrast as updated minus frozen hits, with the paired label-withholding control. Report all signed results. Prior to a deployment claim, specify a minimum useful gain tied to analyst delay and effort, and assess time-to-feedback with actual operators. A fresh negative result is informative.

## Reporting limits

The full profile has seven stage receipts. The GPU checks were added afterwards and are supplementary. Short runs validate plumbing. No comparison here proves universal benefit, priority, field safety or workshop acceptance. Keep any public profile link out of an anonymized submission, check the venue's preprint and self-citation policy, and describe AI assistance and overlapping data accurately.
