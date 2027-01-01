"""Randomized audit sizes with one opportunity to use the reports.

Nature fixes the unknown x before the policy draws K in {0,...,max_k}.
The policy reviews K first-cell items, observes h exact hits, then either
takes the entire remaining first cell or switches to the second cell.
All remaining slots go to that second cell. No later reports are used.
Each branch fills exactly B slots. Randomizing between the two extremes
implements every expected continuation because conditional yield is affine.

Let w[k] be the ex-ante size probabilities and v[k,h] = w[k] p[k,h], where
p[k,h] is the probability of taking the first cell's remainder. The LP uses
sum(w) = 1 and 0 <= v[k,h] <= w[k]. If c = (b-x)/m and q_x(k,h) is the
hypergeometric mass, expected gain over immediately buying B fallback items is

    sum_k w[k] k (x/n - c)
      + sum_{k,h} v[k,h] q_x(k,h) (x - h - (n-k)c).

We verify the solution by recomputing branch payoffs using integer binomial
coefficients. A second check chooses the best continuation after each report
for a candidate least-favorable prior, then the best k. This yields a numerical
lower bound for the lottery, since fixing the prior makes mixing sizes optional.
"""

import csv
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.stats import hypergeom

if __package__:
    from .stopping import CASES
else:
    from stopping import CASES


TOL = 2e-6


def _block(k):
    """Indices for all hit counts at size k within the triangular schedule."""
    return slice(k * (k + 1) // 2, (k + 1) * (k + 2) // 2)


def _optimize(case, x, cap):
    """Solve the full ex-ante LP and return a feasible policy and a prior."""
    sizes = np.arange(cap + 1)
    c = (case.b - x) / case.m
    d = x / case.n - c
    count = _block(cap).stop
    width = len(sizes) + count
    gain = np.empty((len(x), width))
    gain[:, :len(sizes)] = d[:, None] * sizes
    continuation = gain[:, len(sizes):]
    for k in range(cap + 1):
        h = np.arange(k + 1)
        q = hypergeom.pmf(h, case.n, x[:, None], k)
        continuation[:, _block(k)] = q * (
            x[:, None] - h - (case.n - k) * c[:, None]
        )

    # One constraint v[k,h] - w[k] <= 0 for each possible report.
    idx = np.arange(count)
    pairs = coo_matrix(
        (np.r_[-np.ones(count), np.ones(count)],
         (np.r_[idx, idx], np.r_[np.repeat(sizes, sizes + 1), len(sizes) + idx])),
        shape=(count, width + 1),
    )
    risk = csr_matrix(np.column_stack((-gain, -np.ones(len(x)))))
    A = vstack((pairs, risk), format="csr")
    blind = case.n * np.maximum(d, 0)
    rhs = np.r_[np.zeros(count), -blind]
    lp = linprog(
        np.r_[np.zeros(width), 1.0], A_ub=A, b_ub=rhs,
        A_eq=np.r_[np.ones(len(sizes)), np.zeros(count + 1)][None, :],
        b_eq=[1.0], bounds=[(0, 1)] * width + [(None, None)],
        method="highs-ds", options={"primal_feasibility_tolerance": 1e-9,
                                  "dual_feasibility_tolerance": 1e-9},
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    w = lp.x[:len(sizes)]
    v = lp.x[len(sizes):-1]
    residual = max(float(np.max(A @ lp.x - rhs)), abs(w.sum() - 1),
                   float(-lp.x[:-1].min()), float(lp.x[:-1].max() - 1))
    prior = np.maximum(0, -lp.ineqlin.marginals[-len(x):])
    if not (residual < TOL and abs(prior.sum() - 1) < TOL):
        raise ArithmeticError("LP feasibility or dual normalization failed")
    scale = np.repeat(w, sizes + 1)
    p = np.clip(np.divide(v, scale, out=np.zeros_like(v), where=scale > 0), 0, 1)
    if cap == case.n:
        p[_block(cap)] = 0  # No first-cell items remain after this audit.
    w = np.clip(w, 0, 1)
    w /= w.sum()
    predicted = blind - gain @ np.r_[w, np.repeat(w, sizes + 1) * p]
    return w, p, prior / prior.sum(), predicted, lp.fun, residual


def _branches(case, x, k):
    """Directly count outcomes for both continuations, independently of the LP."""
    denom = comb(case.n, k)
    q = np.array([
        [comb(i, h) * comb(case.n - i, k - h) / denom for h in range(k + 1)]
        for i in x.tolist()
    ])
    if np.max(np.abs(q.sum(axis=1) - 1)) > 1e-12:
        raise ArithmeticError("Invalid probability mass for an audit")
    fallback = (case.b - x[:, None]) / case.m
    stop = np.arange(k + 1) + (case.B - k) * fallback
    take = x[:, None] + (case.B - case.n) * fallback
    return q, q * stop, q * take


def _fixed_k(oracle, stop, take):
    """Solve the fixed-size benchmark, with a separate dual consistency check."""
    gain = take - stop
    upper_at_stop = oracle - stop.sum(axis=1)
    lp = linprog(
        np.r_[np.zeros(gain.shape[1]), 1.0],
        A_ub=np.column_stack((-gain, -np.ones(len(oracle)))), b_ub=-upper_at_stop,
        bounds=[(0, 1)] * gain.shape[1] + [(None, None)], method="highs",
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    p = np.clip(lp.x[:-1], 0, 1)
    upper = (oracle - ((1 - p) * stop + p * take).sum(axis=1)).max()
    prior = np.maximum(0, -lp.ineqlin.marginals)
    prior /= prior.sum()
    lower = prior @ oracle - np.maximum(prior @ stop, prior @ take).sum()
    if not (-1e-9 <= upper - lower < TOL):
        raise ArithmeticError("Fixed-size certificate failed")
    return upper


def evaluate(case, cap=None):
    """Evaluate sizes 0 through cap inclusive, or every size if cap is omitted."""
    if cap is None:
        cap = case.n
    if not isinstance(cap, int) or not 0 <= cap <= case.n:
        raise ValueError("Expected an integer cap between zero and n")
    x = np.arange(case.lo, case.hi + 1)
    c = (case.b - x) / case.m
    oracle = np.maximum(case.B * c, x + (case.B - case.n) * c)
    w, p, prior, predicted, value, residual = _optimize(case, x, cap)
    if not (np.all((p >= 0) & (p <= 1)) and np.all(w >= 0)
            and abs(w.sum() - 1) < 1e-12):
        raise ArithmeticError("Invalid lottery probabilities")
    hits = np.zeros(len(x))
    draws = np.zeros(len(x))
    sizes, states = [], []
    key = dict(case=case.name, max_k=cap)
    for k in range(cap + 1):
        q, stop, take = _branches(case, x, k)
        response = p[_block(k)]
        hits += w[k] * ((1 - response) * stop + response * take).sum(axis=1)
        draws += w[k] * (k + (case.n - k) * (q @ response))
        bayes = prior @ oracle - np.maximum(prior @ stop, prior @ take).sum()
        sizes.append(dict(**key, k=k, probability=w[k], prior_best_response_regret=bayes,
                          fixed_k_regret=_fixed_k(oracle, stop, take)))
        states.extend(dict(**key, k=k, h=h, continue_all=response[h])
                      for h in range(k + 1))

    risk = oracle - hits
    upper = risk.max()
    lower = min(row["prior_best_response_regret"] for row in sizes)
    best = min(sizes, key=lambda row: row["fixed_k_regret"])
    error = float(np.max(np.abs(predicted - risk)))
    if not (error < 1e-8 and abs(upper - value) < TOL
            and -1e-9 <= upper - lower < TOL
            and upper <= best["fixed_k_regret"] + TOL):
        raise ArithmeticError(f"Lottery checks failed for {case.name}, cap={cap}")
    summary = dict(
        **key, n=case.n, m=case.m, b=case.b, lo=case.lo, hi=case.hi, B=case.B,
        best_fixed_k=best["k"], best_fixed_regret=best["fixed_k_regret"],
        mean_audit_size=w @ np.arange(cap + 1),
        lottery_regret=upper, lottery_lower_bound=lower, certificate_gap=upper - lower,
        raw_lp_value=value, raw_lp_violation=residual, risk_error=error,
    )
    risks = [dict(**key, x=int(i), reference=oracle[j], lottery_hits=hits[j],
                  lottery_regret=risk[j], mean_first_cell_draws=draws[j],
                  dual_prior=prior[j]) for j, i in enumerate(x)]
    return summary, risks, sizes, states


def run(out):
    """Export all possible sizes, plus a ten-label cap when it restricts choices."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"summary": [], "risks": [], "sizes": [], "states": []}
    for case in CASES:
        for cap in ([case.n, 10] if case.n > 10 else [case.n]):
            summary, risks, sizes, states = evaluate(case, cap)
            tables["summary"].append(summary)
            tables["risks"].extend(risks)
            tables["sizes"].extend(sizes)
            tables["states"].extend(states)
    for name, rows in tables.items():
        with (out / f"lottery_{name}.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
