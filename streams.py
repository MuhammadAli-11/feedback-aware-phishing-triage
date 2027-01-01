"""Repeated finite queues for CAO. Requires only NumPy and the Python standard library.

Run from Python with run(output_directory, full=False, seed=2027) or use
python streams.py --out results [--full] [--seed 2027]. Smoke is for checking
execution only. Every replicate is an independent trajectory conditional on
the synthetic schedule. Queues within a trajectory share a policy history.

Cell order is (11,10,01,00). A separate, fully labelled historical queue
supplies initial rates to every policy. Its x is 8 except in the reverse
experiment, where x is 50. Policies see capacities, their own purchased
reports as they arrive, and that same historical calibration. They never
receive current class totals, scenario names, change dates or oracle rates.
The oracle is an evaluation-only ranking by true current *cell* rates.
Its expected yield minus a realized yield can be negative.

At delay zero the probe reports arrive before the remaining allocation,
and the completed queue enters history at the start of the next queue.
Delay d>=1 releases all reports from t together at the start of t+d.
Unreturned reports at the horizon have no value. Symmetric report errors
affect feedback only. A shared random ordering and shared report corruption
in each cell pair every policy and timing/noise comparison by item.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


CAP = np.array([73, 512, 1267, 48148])
BUDGET, K = 500, 10
PRIOR, DISCOUNT = 10.0, 0.75
SCENARIOS = ("stable", "abrupt", "reverse", "gradual", "visible")
POLICIES = (
    "historical", "capacity_rescaled", "blind_11", "current_11",
    "discounted_no_probe", "discounted_11", "gated_11", "thompson_11",
    "ucb_11", "random_probe", "disagreement_probe",
)
INDEX = {p: i for i, p in enumerate(POLICIES)}
ADAPTIVE = INDEX["discounted_11"]
BLIND = INDEX["blind_11"]


def _positives(x):
    return np.array([x, 90 - x, 350 - x, 60 + x])


def _schedule(scenario, t, horizon):
    """t is zero based. Change starts at horizon/3, gradual ramp lasts one third."""
    third = horizon // 3
    cap = CAP.copy()
    x = 50 if scenario == "reverse" else 8
    if t >= third:
        if scenario == "abrupt":
            x = 50
        elif scenario == "reverse":
            x = 8
        elif scenario == "gradual":
            x = round(8 + 42 * min(t - third + 1, third) / third)
        elif scenario == "visible":
            # Additional false positives in detector C, taken from cell 00.
            cap[2:] += [2233, -2233]
    return cap, _positives(x)


def _allocate(score, available, budget):
    """Greedy exact quota over the last axis. Stable ties use 11,10,01,00."""
    order = np.argsort(-score, axis=-1, kind="stable")
    caps = np.take_along_axis(np.broadcast_to(available, score.shape), order, axis=-1)
    left = budget - (np.cumsum(caps, axis=-1) - caps)
    picked = np.minimum(caps, np.maximum(0, left))
    result = np.empty_like(picked)
    np.put_along_axis(result, order, picked, axis=-1)
    return result


def _prefixes(cap, positives, reps, draws, flips):
    """Exact uniform prefixes without replacement, materializing at most B items.

    Draw the success count in the first m positions from a hypergeometric,
    then uniformly permute those m binary labels independently per replicate.
    Thus smaller (even adaptively chosen) prefixes are nested and paired.
    """
    truth = np.zeros((reps, 4, BUDGET + 1), dtype=np.int16)
    reports = np.zeros_like(truth)
    for j, (n, y) in enumerate(zip(cap, positives)):
        m = min(n, BUDGET)
        count = draws.hypergeometric(y, n - y, m, size=(reps, 1))
        ordered = draws.permuted(np.arange(m) < count, axis=1)
        corrupted = ordered ^ (flips.random(ordered.shape) < 0.10)
        np.cumsum(ordered, axis=1, out=truth[:, j, 1:m + 1])
        np.cumsum(corrupted, axis=1, out=reports[:, j, 1:m + 1])
    return truth, reports


def _read(prefixes, purchases):
    """Reveal prefix totals for precisely the purchased counts, by cell."""
    return prefixes[np.arange(prefixes.shape[0])[:, None], np.arange(4), purchases]


def _probes(cap, reps, rng):
    """The two random controls sample items uniformly within their allowed pool."""
    probes = np.zeros((len(POLICIES), reps, 4), dtype=int)
    probes[BLIND:, :, 0] = K
    probes[INDEX["discounted_no_probe"]] = 0
    probes[INDEX["random_probe"]] = rng.multivariate_hypergeometric(cap, K, size=reps)
    probes[INDEX["disagreement_probe"]] = rng.multivariate_hypergeometric(
        cap * [0, 1, 1, 0], K, size=reps
    )
    return probes


def _decide(source, cap, probes, returned, past_n, past_h, rng):
    """Policy boundary. Only purchased reports and observable capacities enter.

    The source regularizer has mass 10 per cell. Adaptive histories count
    every reviewed item once and decay by .75 per subsequent queue. The
    simple current-only rule uses no past, the blind rule ignores reports.
    Capacity rescaling assumes positive COUNTS transfer from the source.
    Thompson and UCB use one batch score per cell after the same ten probes.
    Discounted beta pseudocounts are heuristics for a finite, changing queue.
    Gating uses the historical ranking unless the top mean beats second place
    by more than one pooled beta standard deviation. No coverage guarantee.

    The shadow action holds discounted_11 history and probe items fixed,
    withholding only current reports. It never updates a separate history.
    """
    prior = source / CAP
    denom = PRIOR + past_n
    numer = PRIOR * prior + past_h
    shadow_score = numer[ADAPTIVE] / denom[ADAPTIVE]
    if returned is not None:
        denom = denom + probes
        numer = numer + returned
    mean = numer / denom
    sd = np.sqrt(mean * (1 - mean) / (denom + 1))
    score = mean.copy()
    score[INDEX["historical"]] = prior
    score[INDEX["capacity_rescaled"]] = np.minimum(1.0, source / cap)
    score[BLIND] = prior
    i = INDEX["current_11"]
    score[i] = prior if returned is None else (PRIOR * prior + returned[i]) / (PRIOR + probes[i])
    i = INDEX["thompson_11"]
    score[i] = rng.beta(numer[i], denom[i] - numer[i])
    i = INDEX["ucb_11"]
    score[i] += 1.96 * sd[i]
    i = INDEX["gated_11"]
    top = np.argsort(-mean[i], axis=-1, kind="stable")[:, :2]
    leaders = np.take_along_axis(mean[i], top, axis=1)
    se = np.linalg.norm(np.take_along_axis(sd[i], top, axis=1), axis=1)
    score[i, leaders[:, 0] - leaders[:, 1] <= se] = prior
    left = BUDGET - probes.sum(axis=-1, keepdims=True)
    totals = probes + _allocate(score, cap - probes, left)
    shadow = probes[ADAPTIVE] + _allocate(shadow_score, cap - probes[ADAPTIVE], BUDGET - K)
    return totals, shadow


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _trajectory(scenario, horizon, reps, seed, delay, noise):
    """Return all per-queue rewards, shadow rewards, allocations and oracle means."""
    source = _positives(50 if scenario == "reverse" else 8)
    # Reuse the same latent streams across feedback conditions. Isolate the
    # policy RNG so allocation changes cannot change the simulated population.
    streams = np.random.SeedSequence([seed, SCENARIOS.index(scenario)]).spawn(4)
    draws, flips, probe_rng, policy_rng = map(np.random.default_rng, streams)
    shape = (len(POLICIES), reps, 4)
    past_n, past_h = np.zeros(shape), np.zeros(shape)
    pending = {}
    rewards = np.empty((horizon, len(POLICIES), reps), dtype=np.int16)
    shadow_hits = np.empty((horizon, reps), dtype=np.int16)
    allocations = np.empty((horizon,) + shape, dtype=np.int16)
    oracle = np.empty(horizon)
    for t in range(horizon):
        past_n *= DISCOUNT
        past_h *= DISCOUNT
        if t in pending:
            arrived_n, arrived_h = pending.pop(t)
            past_n += arrived_n
            past_h += arrived_h
        cap, pos = _schedule(scenario, t, horizon)
        truth, noisy = _prefixes(cap, pos, reps, draws, flips)
        observed = noisy if noise else truth
        probes = _probes(cap, reps, probe_rng)
        returned = _read(observed, probes) if delay == 0 else None
        take, shadow = _decide(source, cap, probes, returned, past_n, past_h, policy_rng)
        _check(np.all((probes <= take) & (take <= cap)) and np.all(take.sum(-1) == BUDGET),
               "Allocation violates the budget, capacity or probe obligation")
        _check(np.all(shadow.sum(-1) == BUDGET) and np.all((shadow >= probes[ADAPTIVE]) &
               (shadow <= cap)), "Invalid shadow")
        if delay:
            _check(np.array_equal(take[ADAPTIVE], shadow), "Delayed probe affected current action")
            _check(np.array_equal(take[INDEX["current_11"]], take[BLIND]), "Premature feedback")
        # Includes the original probes once. Do not add their reports separately.
        pending[t + max(1, delay)] = (take, _read(observed, take))
        allocations[t] = take
        rewards[t] = _read(truth, take).sum(-1)
        shadow_hits[t] = _read(truth, shadow).sum(-1)
        oracle[t] = _allocate(pos / cap, cap, BUDGET) @ (pos / cap)
    return rewards, shadow_hits, allocations, oracle


def _self_check():
    """Check the pilot invariant, exact prefix sampling and a no-peeking identity."""
    for scenario in SCENARIOS:
        for t in range(12):
            cap, y = _schedule(scenario, t, 12)
            _check(cap.sum() == 50000 and y.sum() == 500 and np.all((0 <= y) & (y <= cap)),
                   "Infeasible schedule")
            _check(y[0] + y[1] == 90 and y[0] + y[2] == 350, "Incorrect positive margins")
            if scenario != "visible":
                _check(np.array_equal(cap, CAP), "Visible change in hidden condition")
    truth, _ = _prefixes(CAP, _positives(8), 12, np.random.default_rng(4),
                         np.random.default_rng(5))
    _check(np.all(truth[:, 0, 73] == 8), "Exhaustive sample changed the cell count")
    _check(np.all(np.isin(np.diff(truth[:, 0, :74], axis=1), [0, 1])), "Invalid prefix")
    a = _trajectory("abrupt", 6, 6, 91, 2, False)
    b = _trajectory("abrupt", 6, 6, 91, 2, True)
    _check(np.array_equal(a[2][:2], b[2][:2]), "Noise visible before first return")
    _check(np.array_equal(a[0][:, :BLIND + 1], b[0][:, :BLIND + 1]), "Unpaired controls")


def _row_writer(file):
    writer = None

    def write(row):
        nonlocal writer
        if writer is None:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)

    return write


def run(out, full=False, seed=2027):
    """Write streams_{summary,queues,replicates}.csv in out. Returns None.

    Full = 512 replicates x 48 queues. Smoke = 16 x 12. Each of five schedules
    crosses delay 0/2 queues and flip probability 0/.10. Summary values are
    per-queue means across independent replicate trajectories. MCSEs use
    paired trajectory means, never pooled queues. The 'post' window starts
    at the onset (including the ramp). Replicate files retain cumulative
    yields separately before/after onset. The shadow is a diagnostic of
    immediate feedback at the actual history, not a competing policy.
    """
    _self_check()
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    horizon, reps = (48, 512) if full else (12, 16)
    cut = horizon // 3
    windows = {"all": slice(None), "pre": slice(0, cut), "post": slice(cut, None)}
    with (path / "streams_summary.csv").open("w", newline="", encoding="utf-8") as summary, \
            (path / "streams_queues.csv").open("w", newline="", encoding="utf-8") as queues, \
            (path / "streams_replicates.csv").open("w", newline="", encoding="utf-8") as traces:
        write_summary, write_queue, write_trace = map(_row_writer, (summary, queues, traces))
        for scenario in SCENARIOS:
            paired = None
            for delay in (0, 2):
                for noise in (False, True):
                    key = dict(profile="full" if full else "smoke", seed=seed, scenario=scenario,
                               horizon=horizon, replicates=reps, delay=delay, flip_p=0.1 if noise else 0.0,
                               budget=BUDGET)
                    hits, shadow, takes, oracle = _trajectory(scenario, horizon, reps, seed, delay, noise)
                    if paired is None:
                        paired = hits[:, :BLIND + 1].copy()
                    _check(np.array_equal(paired, hits[:, :BLIND + 1]), "Control pairing failed")
                    changed = np.any(takes != takes[:, :1], axis=-1)
                    columns = {}
                    for window, w in windows.items():
                        scores = hits[w].mean(axis=0)
                        ideal = oracle[w].mean()
                        for j, policy in enumerate(POLICIES):
                            dif = scores[j] - scores[0]
                            blind = scores[j] - scores[BLIND]
                            direct = scores[j] - shadow[w].mean(axis=0) if j == ADAPTIVE else None
                            write_summary(dict(
                                **key, window=window, queues=len(oracle[w]), policy=policy,
                                probe_k=0 if policy in ("historical", "capacity_rescaled",
                                                        "discounted_no_probe") else K,
                                mean_hits=scores[j].mean(), oracle_expected=ideal,
                                mean_gap=ideal - scores[j].mean(),
                                delta_historical=dif.mean(), mcse_historical=dif.std(ddof=1) / np.sqrt(reps),
                                delta_blind_11=blind.mean(), mcse_blind_11=blind.std(ddof=1) / np.sqrt(reps),
                                changed_vs_historical=changed[w, j].mean(),
                                delta_shadow=direct.mean() if direct is not None else "",
                                mcse_shadow=direct.std(ddof=1) / np.sqrt(reps) if direct is not None else "",
                            ))
                            if window != "all":
                                columns[window + "_" + policy] = hits[w, j].sum(axis=0)
                        if window != "all":
                            columns[window + "_shadow_11"] = shadow[w].sum(axis=0)
                    for r in range(reps):
                        write_trace(dict(**key, replicate=r, **{k: v[r] for k, v in columns.items()}))
                    for t in range(horizon):
                        cap, y = _schedule(scenario, t, horizon)
                        for j, policy in enumerate(POLICIES):
                            counts = takes[t, j].mean(axis=0)
                            write_queue(dict(
                                **key, queue=t + 1, window="pre" if t < cut else "post",
                                x=y[0], n01=cap[2], policy=policy, mean_hits=hits[t, j].mean(),
                                oracle_expected=oracle[t], changed_vs_historical=changed[t, j].mean(),
                                mean_11=counts[0], mean_10=counts[1], mean_01=counts[2], mean_00=counts[3],
                                shadow_hits=shadow[t].mean() if j == ADAPTIVE else "",
                            ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    run(args.out, args.full, args.seed)
