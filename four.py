"""Check when observing clean audit labels improves a forced four-cell design.

Counts follow (11, 10, 01, 00). The budget B includes k uniform draws from
cell j. The blind policy buys the same k draws, then ignores the hit count.
The feedback policy uses that count, once. Regret is against a static
quota-B allocation with known cell rates, before sampling.

The certificate uses rational arithmetic. If the reference is nonaffine on
the feasible integer range, every interior state's blind regret is strictly
below the chord joining the endpoints. A least-favorable distribution that
also certifies equality must therefore be supported on those endpoints.
Write w for the mass on the lower endpoint. Blind Bayes regret is concave
and piecewise linear in w. Its breakpoints occur at cell-rate crossings.
For a blind-optimal w, feedback has zero value exactly when a *single*
continuation maximizes Bayes hits for every possible report. An intersection
of optimal faces, if nonempty, contains a vertex of the allocation polytope.
We check those vertices with one-dimensional linear inequalities in w.
The output witness_fill is a common Bayes best response proving equality
of dual values. It need not itself be the minimax randomized allocation.
For affine references we withhold this test, including one- and two-state
ranges. There may be interior least-favorable states.

Two independent floating-point programs use all feasible states, with
one continuation vector or k+1 vectors. The numerical check reports a
policy-versus-prior gap and a conservative tolerance in expected hits.
An unresolved LP difference is never treated as proof of exact equality.
Measured rows describe a retrospective stress test conditional on known
aggregate margins. They are neither independent observations nor forecasts.
"""

import csv
from fractions import Fraction as F
from itertools import combinations, permutations
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import hypergeom


CELLS = ("11", "10", "01", "00")
DATA = Path(__file__).resolve().parent / "data" / "counts.npz"


def _family(n, y):
    """y supplies only a feasible set of released margins to the decisions."""
    a, b, M = y[0] + y[1], y[0] + y[2], sum(y)
    lo = max(0, a - n[1], b - n[2], a + b - M)
    hi = min(n[0], a, b, n[3] + a + b - M)
    return [(x, a - x, b - x, M - a - b + x) for x in range(lo, hi + 1)]


def _fill(cap, budget, order):
    t = [0] * 4
    for i in order:
        t[i] = min(budget, cap[i])
        budget -= t[i]
    return tuple(t)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _oracle(n, y, B):
    r = tuple(F(a, b) for a, b in zip(y, n))
    return _dot(_fill(n, B, sorted(range(4), key=r.__getitem__, reverse=True)), r)


def _cut(interval, left, right):
    """Intersect with w*left + (1-w)*right >= 0, including boundary ties."""
    lo, hi = interval
    if left == right:
        return interval if left >= 0 else None
    root = right / (right - left)
    if left > right:
        lo = max(lo, root)
    else:
        hi = min(hi, root)
    return (lo, hi) if lo <= hi else None


def _certificate(n, Y, B, j, k):
    """Return exact forced-blind value, maximizing interval and a witness."""
    cap = tuple(v - k * (i == j) for i, v in enumerate(n))
    vertices = sorted({_fill(cap, B - k, p) for p in permutations(range(4))})
    ends = (Y[0], Y[-1])
    ref = [_oracle(n, y, B) for y in ends]
    # Convexity makes one strictly interior chord test sufficient.
    affine = (len(Y) <= 2 or
              _oracle(n, Y[1], B) == ref[0] + (ref[1] - ref[0]) / (len(Y) - 1))
    rates = [tuple(F(v, s) for v, s in zip(y, n)) for y in ends]
    lines = [tuple(o - k * r[j] - _dot(t, r) for r, o in zip(rates, ref))
             for t in vertices]
    candidates = {F(0), F(1)}
    for i, l in combinations(range(4), 2):
        a, b = (r[i] - r[l] for r in rates)
        if a != b:
            root = b / (b - a)
            if 0 < root < 1:
                candidates.add(root)
    value = max(min(b + w * (a - b) for a, b in lines) for w in candidates)
    interval = (F(0), F(1))
    for a, b in lines:
        interval = _cut(interval, a - value, b - value)
        if interval is None:
            raise ArithmeticError("Empty blind maximizer interval")
    if affine:
        return value, interval, "skipped_affine", None

    # Unnormalized posterior scores. Impossible (endpoint, h) pairs get
    # zero weight. Each feasible transfer from i to l must be unprofitable.
    tests = {}
    denom = comb(n[j], k)
    for h in range(k + 1):
        scores = []
        for y in ends:
            p = F(comb(y[j], h) * comb(n[j] - y[j], k - h), denom)
            scores.append(tuple(p * (v - h * (i == j)) / cap[i]
                                for i, v in enumerate(y)))
        for i, l in permutations(range(4), 2):
            tests.setdefault((i, l), []).append(tuple(s[i] - s[l] for s in scores))
    for t in vertices:
        feasible = interval
        for (i, l), inequalities in tests.items():
            if t[i] == 0 or t[l] == cap[l]:
                continue
            for a, b in inequalities:
                feasible = _cut(feasible, a, b)
                if feasible is None:
                    break
            if feasible is None:
                break
        if feasible is not None:
            return value, interval, "zero", (feasible[0], t)
    return value, interval, "positive", None


def _greedy(scores, cap, quota):
    """Numerical oracle, vectorized over rows and independent of _fill."""
    ix = np.argsort(-scores, axis=-1)
    limits = cap[ix]
    take = np.clip(quota - (limits.cumsum(axis=-1) - limits), 0, limits)
    return np.sum(take * np.take_along_axis(scores, ix, axis=-1), axis=-1)


def _lp(n, Y, B, j, k, feedback):
    """Solve the all-state minimax program and evaluate both saddle bounds."""
    cap = np.array(n, dtype=float)
    y = np.asarray(Y, dtype=float)
    rates = y / cap
    ref = _greedy(rates, cap, B)
    cap[j] -= k
    if feedback:
        h = np.arange(k + 1)
        mass = hypergeom.pmf(h[None, :], n[j], y[:, j, None], k)
        if np.max(abs(mass.sum(axis=1) - 1)) > 1e-9:
            raise ArithmeticError("Hypergeometric row failed normalization")
        mass /= mass.sum(axis=1, keepdims=True)
        coeff = mass[:, :, None] * y[:, None, :]
        coeff[:, :, j] -= mass * h
        coeff /= cap
        base = ref - mass @ h
    else:
        # Unobserved depletion leaves expected residual rates unchanged.
        coeff = rates[:, None, :]
        base = ref - k * rates[:, j]
    blocks = coeff.shape[1]
    mat = coeff.reshape(len(y), -1)
    eq = np.kron(np.eye(blocks), np.ones((1, 4)))
    for method in ("highs-ds", "highs-ipm"):
        result = linprog(
            np.r_[np.zeros(mat.shape[1]), 1.0],
            A_ub=np.column_stack((-mat, -np.ones(len(y)))), b_ub=-base,
            A_eq=np.column_stack((eq, np.zeros(blocks))), b_eq=np.full(blocks, B - k),
            bounds=[(0, s) for s in np.tile(cap, blocks)] + [(None, None)],
            method=method,
            options={"presolve": method == "highs-ipm", "primal_feasibility_tolerance": 1e-9,
                     "dual_feasibility_tolerance": 1e-9},
        )
        if result.success:
            break
    if not result.success:
        raise ArithmeticError(result.message)
    # Tiny event masses can magnify solver scaling errors in a fill. Clip
    # and rebalance each quota, then score this *feasible* policy afresh.
    t = np.clip(result.x[:-1].reshape(blocks, 4), 0, cap)
    for i in range(4):
        t[:, i] += np.clip(B - k - t.sum(axis=1), -t[:, i], cap[i] - t[:, i])
    violation = max(np.max(abs(t.sum(axis=1) - (B - k))), np.max(-t), np.max(t - cap))
    if violation > 1e-7:
        raise ArithmeticError("Infeasible numerical fill")
    # Evaluate the recovered policy at every state. Independently take a
    # best response to the normalized dual prior for a lower bound.
    upper = float(np.max(base - mat @ t.ravel()))
    prior = np.maximum(0, -result.ineqlin.marginals)
    if prior.sum() <= 0:
        raise ArithmeticError("Missing dual state weights")
    prior /= prior.sum()
    scores = (prior @ mat).reshape(blocks, 4)
    lower = float(prior @ base - _greedy(scores, cap, B - k).sum())
    if lower > upper + 1e-7 or upper - lower > 1e-4:
        raise ArithmeticError("Inconsistent LP evaluation")
    return upper, max(0.0, upper - lower) + 10 * violation


def _check(source, case, n, y, B, j, k):
    n, y = tuple(map(int, n)), tuple(map(int, y))
    B, j, k = int(B), int(j), int(k)
    if (len(n) != 4 or len(y) != 4 or min(n) <= 0 or
            any(a < 0 or a > b for a, b in zip(y, n)) or
            not (0 <= j < 4 and 0 < k < n[j] and k < B <= sum(n))):
        raise ValueError("Invalid table or audit")
    Y = _family(n, y)
    val, interval, prediction, witness = _certificate(n, Y, B, j, k)
    blind, b_gap = _lp(n, Y, B, j, k, False)
    adapt, a_gap = _lp(n, Y, B, j, k, True)
    gain = blind - adapt
    # Keep the exact sign separate from what the numerical LP can resolve.
    tol = 2e-7 + 1e-10 * B + b_gap + a_gap
    if abs(blind - float(val)) > tol or gain < -tol:
        raise ArithmeticError((source, case, "blind value or nesting", blind, adapt, val))
    if prediction == "skipped_affine":
        check = "skipped_affine"
    elif prediction == "zero":
        if gain > tol:
            raise ArithmeticError((source, case, "zero contradicted", gain, tol))
        check = "zero_compatible"
    else:
        check = "positive_resolved" if gain > tol else "unresolved"
    return dict(source=source, case=case, B=B, first=CELLS[j], k=k,
                **dict(zip(("n" + c for c in CELLS), n)),
                **dict(zip(("y" + c for c in CELLS), y)),
                lo=Y[0][0], hi=Y[-1][0], blind_exact=str(val),
                w_lo=str(interval[0]), w_hi=str(interval[1]),
                certificate=prediction, witness_w=str(witness[0]) if witness else "",
                witness_fill=" ".join(map(str, witness[1])) if witness else "",
                blind_lp=blind, feedback_lp=adapt, gain_lp=gain,
                blind_gap=b_gap, feedback_gap=a_gap, tolerance=tol, check=check)


def run(out, full, seed):
    """Write four_cases.csv and four_summary.csv. No external data calls.

    Each measured array is pooled once. The stress grid fixes k=10 and
    crosses all four first cells with budgets 500, floor(N/10), floor(N/3).
    Random tables have 4..60 items and 1..n_i-1 positives in each cell.
    Budgets are uniform on 2..N-1, first cells uniform, and k uniform on
    1..min(10,B-1,n_j-1). Smoke draws are a prefix of the 500 full draws.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    # The first two cases match the worked example. The third has a true
    # improvement below the reporting tolerance. The last two test scope.
    for name, n, y, k, want in (
        ("match", (8, 10, 8, 10), (3, 1, 3, 1), 2, "zero"),
        ("third", (8, 10, 8, 10), (3, 1, 3, 1), 3, "positive"),
        ("tiny", (100000, 200000, 100000, 200000), (3, 1, 3, 1), 2, "positive"),
        ("affine", (8, 40, 8, 40), (5, 1, 1, 1), 2, "skipped_affine"),
        ("singleton", (6, 6, 6, 6), (0, 0, 3, 1), 2, "skipped_affine"),
    ):
        row = _check("control", name, n, y, 8, 0, k)
        if row["certificate"] != want or (row["check"] == "unresolved") != (name == "tiny"):
            raise ArithmeticError(("Failed control", row))
        rows.append(row)
    rng = np.random.default_rng([int(seed), 410])
    for ix in range(500 if full else 16):
        n = rng.integers(4, 61, size=4)
        y = rng.integers(1, n)
        B = rng.integers(2, n.sum())
        j = rng.integers(4)
        k = rng.integers(1, min(11, B, n[j]))
        rows.append(_check("random", ix, n, y, B, j, k))
    with np.load(DATA, allow_pickle=False) as data:
        expected = {f"{mode}_{variant}" for mode in ("basic", "full")
                    for variant in ("original", "rephrased")}
        if set(data.files) != expected:
            raise ValueError("Expected the four released flag tables")
        for key in sorted(expected):
            raw = data[key]
            if raw.shape != (3300, 8) or not np.issubdtype(raw.dtype, np.integer):
                raise ValueError("Unexpected flag table")
            counts = raw.sum(axis=0, dtype=np.int64)
            n, y = counts[:4], counts[4:]
            for B in (500, n.sum() // 10, n.sum() // 3):
                for j in range(4):
                    rows.append(_check("measured", key, n, y, B, j, 10))
    summary = []
    for group in ("control", "random", "measured"):
        group_rows = [r for r in rows if r["source"] == group]
        summary.append(dict(
            source=group, seed=seed, total=len(group_rows),
            **{s: sum(r["check"] == s for r in group_rows)
               for s in ("skipped_affine", "zero_compatible", "positive_resolved", "unresolved")},
            max_lp_gap=max(max(r["blind_gap"], r["feedback_gap"]) for r in group_rows),
        ))
    for name, records in (("four_cases", rows), ("four_summary", summary)):
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
