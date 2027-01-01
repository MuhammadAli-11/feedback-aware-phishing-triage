"""Minimax stopping with immediate, correct labels and a fixed review budget.

Review the first cell in a uniformly random order. After each observation
(also at time zero), either continue or irrevocably fill all unused slots
uniformly from the second cell. Only these two cells can be bought. We
require n <= B <= m so a switch is feasible at every time through n.
With a feedback cap C < n, the last decision is made at t=C. Either switch
or commit to taking the remaining n-C first-cell items without using their
reports. Randomizing between those extremes realizes any expected final
allocation. No state, transition or observation beyond C is included.

At t draws, all binary prefixes with h hits are equiprobable conditional
on h, for every feasible x. Let u[t,h] and z[t,h] denote the fractions
of those prefixes reached and continued, averaging policy randomness.
Counting prefixes gives

    u[0,0] = 1
    u[t,h] = ((t-h) z[t-1,h] + h z[t-1,h-1]) / t

with missing terms zero. Thus 0 <= z <= u is necessary. It is sufficient
because continuing with probability z/u realizes these flows. The LP
therefore covers history-dependent randomized stopping in this class.
The gain over switching immediately is the sum over states of z times
the unconditional hypergeometric probability times the remaining rate
difference. At t=C<n multiply the rate difference by n-C for the irrevocable
final purchase. Regret uses the expected hits of a static rate oracle.

In the exported policy use stopping_continue_one before the cap and
stopping_continue_all at the cap. Otherwise switch permanently. The column
fixed_k_continue_all belongs to the separate single-look benchmark.
Mean draws count all first-cell purchases, including any final block.
Mean observed prefix counts only draws through the last feedback opportunity.

The implementation checks the policy using forward probability propagation
and checks the lower bound with a separate Bayesian stopping recursion.
All certificates are numerical. Importing the module does not run a study.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.stats import hypergeom


@dataclass(frozen=True)
class Case:
    """Two pools of n,m items, x,b-x positives, and one fixed audit size k."""

    name: str
    n: int
    m: int
    b: int
    lo: int
    hi: int
    B: int
    k: int

    def __post_init__(self):
        if not (1 <= self.k < self.n <= self.B <= self.m):
            raise ValueError("Need 1 <= k < n <= B <= m")
        if not (max(0, self.b - self.m) <= self.lo < self.hi <= min(self.n, self.b)):
            raise ValueError("Infeasible positive counts")
        if not self.lo < self.b * self.n / (self.n + self.m) < self.hi:
            raise ValueError("This comparison assumes a strict rate reversal")


CASES = (
    Case("pilot", 73, 1267, 350, 0, 73, 500, 9),
    Case("moment_match", 8, 8, 6, 2, 4, 8, 3),
)
TOL = 2e-6


def _index(t, h):
    """Flatten the triangle of nonterminal states in chronological order."""
    return t * (t + 1) // 2 + h


def _solve(gain, regret, flow=None):
    """Minimize worst regret over continuation weights subject to flow."""
    width = gain.shape[1]
    A = csr_matrix(np.column_stack((-gain, -np.ones(len(regret)))))
    rhs = -regret
    if flow is not None:
        A = vstack((flow, A), format="csr")
        rhs = np.r_[1.0, np.zeros(width - 1), rhs]
    result = linprog(
        np.r_[np.zeros(width), 1.0], A_ub=A, b_ub=rhs,
        bounds=[(0.0, 1.0)] * width + [(None, None)], method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-9,
                 "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = result.x[:-1]
    residual = max(0.0, float(np.max(A @ result.x - rhs)),
                   float(-weights.min()), float(weights.max() - 1))
    prior = np.maximum(0.0, -result.ineqlin.marginals[-len(regret):])
    if not (residual <= TOL and abs(prior.sum() - 1) <= TOL):
        raise ArithmeticError("LP feasibility or dual normalization failed")
    return weights, result.fun, prior / prior.sum(), residual


def _fixed_audit(case, x, rate, oracle):
    """Optimize a single look at k. Continue to n, or switch at k."""
    n, k, B = case.n, case.k, case.B
    h = np.arange(k + 1)
    q = hypergeom.pmf(h, n, x[:, None], k)
    stop = h + (B - k) * rate[:, None]
    take_all = (x + (B - n) * rate)[:, None]
    base_loss = oracle - (q * stop).sum(axis=1)
    gain = q * (take_all - stop)
    p, value, prior, _ = _solve(gain, base_loss)
    p = np.clip(p, 0, 1)
    hits = (q * (p * take_all + (1 - p) * stop)).sum(axis=1)
    lower = prior @ base_loss - np.maximum(0.0, prior @ gain).sum()
    if max(abs((oracle - hits).max() - value), abs(value - lower)) > TOL:
        raise ArithmeticError("Fixed audit certificate failed")
    return p, hits


def _stopping_lp(case, x, rate, oracle, cap):
    """Construct the triangular LP and convert its solution to a policy."""
    n = case.n
    levels = min(n, cap + 1)
    width = _index(levels, 0)
    gain = np.empty((len(x), width))
    rows, cols, data = [], [], []
    for t in range(levels):
        h = np.arange(t + 1)
        q = hypergeom.pmf(h, n, x[:, None], t)
        gain[:, _index(t, h)] = q * ((x[:, None] - h) / (n - t) - rate[:, None])
        if t == cap:
            gain[:, _index(t, h)] *= n - t
        for j in range(t + 1):
            i = _index(t, j)
            rows.append(i)
            cols.append(i)
            data.append(1.0)
            if j < t:
                rows.append(i)
                cols.append(_index(t - 1, j))
                data.append(-(t - j) / t)
            if j > 0:
                rows.append(i)
                cols.append(_index(t - 1, j - 1))
                data.append(-j / t)
    flow = coo_matrix((data, (rows, cols)), shape=(width, width + 1))
    loss = oracle - case.B * rate
    raw, value, prior, residual = _solve(gain, loss, flow)

    # Project tiny numerical violations forward before computing probabilities.
    reached, continued, policy = [], [], []
    for t in range(cap + 1):
        h = np.arange(t + 1)
        if t == 0:
            u = np.ones(1)
        else:
            prev = continued[-1]
            u = ((t - h) * np.r_[prev, 0] + h * np.r_[0, prev]) / t
        z = np.clip(raw[_index(t, h)], 0, u) if t < n else np.zeros(n + 1)
        reached.append(u)
        continued.append(z)
        policy.append(np.divide(z, u, out=np.zeros_like(u), where=u > 0))
    predicted = loss - gain @ np.concatenate(continued[:levels])
    return policy, reached, continued, prior, predicted, value, residual


def _verify(case, x, rate, oracle, policy, prior):
    """Recompute performance and a Bayes bound without LP coefficients.

    Forward propagation uses actual without-replacement transitions at each x.
    A second, unstopped chain tracks the prior joint mass of x and each state.
    Backward induction on its posterior gives the best expected hits possible
    for this prior, hence a lower bound on worst-case regret.
    """
    mass = np.ones((len(x), 1))
    joint = prior[:, None]
    stopped = np.zeros(len(x))
    hits = np.zeros(len(x))
    draws = np.zeros(len(x))
    observed = np.zeros(len(x))
    cap = len(policy) - 1
    stop_values, predictions = [], []
    for t, p in enumerate(policy):
        h = np.arange(t + 1)
        if not (np.all(p >= 0) and np.all(p <= 1)):
            raise ArithmeticError("Invalid stopping probabilities")
        reward = h + (case.B - t) * rate[:, None]
        done = mass * (1 - p)
        stopped += done.sum(axis=1)
        hits += (done * reward).sum(axis=1)
        draws += t * done.sum(axis=1)
        observed += t * done.sum(axis=1)
        norm = joint.sum(axis=0)
        posterior = np.divide(joint, norm, out=np.zeros_like(joint), where=norm > 0)
        stop_values.append((posterior * reward).sum(axis=0))
        if t == cap:
            # Resolve the final purchase in this state without any successors.
            commit = mass * p
            take_all = x + (case.B - case.n) * rate
            stopped += commit.sum(axis=1)
            hits += take_all * commit.sum(axis=1)
            draws += case.n * commit.sum(axis=1)
            observed += cap * commit.sum(axis=1)
            if cap < case.n:
                stop_values[-1] = np.maximum(stop_values[-1], take_all @ posterior)
            break
        # Impossible states have zero mass. Give them valid dummy transitions.
        hit_prob = np.clip((x[:, None] - h) / (case.n - t), 0, 1)
        predictions.append((posterior * hit_prob).sum(axis=0))

        def advance(current):
            nxt = np.zeros((len(x), t + 2))
            nxt[:, :-1] += current * (1 - hit_prob)
            nxt[:, 1:] += current * hit_prob
            return nxt

        mass = advance(mass * p)
        joint = advance(joint)
    best = stop_values[-1]
    for t in reversed(range(cap)):
        p = predictions[t]
        best = np.maximum(stop_values[t], (1 - p) * best[:-1] + p * best[1:])
    lower = prior @ oracle - best[0]
    return hits, draws, observed, lower, float(np.max(np.abs(stopped - 1)))


def evaluate(case, cap=None):
    """Compare with the fixed k benchmark at a common feedback limit >= k."""
    if cap is None:
        cap = case.n
    if not isinstance(cap, int) or not case.k <= cap <= case.n:
        raise ValueError("Need an integer feedback limit between fixed k and n")
    name = case.name if cap == case.n else f"{case.name}_cap{cap}"
    x = np.arange(case.lo, case.hi + 1)
    rate = (case.b - x) / case.m
    d = x / case.n - rate
    oracle = np.maximum(case.B * rate, x + (case.B - case.n) * rate)
    slots = case.n * d[-1] / (d[-1] - d[0])
    static = case.B * rate + slots * d
    fixed_p, fixed_hits = _fixed_audit(case, x, rate, oracle)
    policy, u, z, prior, predicted, value, residual = _stopping_lp(case, x, rate, oracle, cap)
    hits, draws, observed, lower, mass_error = _verify(case, x, rate, oracle, policy, prior)
    risk = oracle - hits
    upper = risk.max()
    error = float(np.max(np.abs(risk - predicted)))
    fixed_risk = (oracle - fixed_hits).max()
    if not (mass_error < 1e-10 and error < 1e-8 and abs(upper - value) < TOL
            and -1e-9 <= upper - lower <= TOL and upper <= fixed_risk + TOL
            and observed.max() <= cap + 1e-9 and np.all(observed <= draws + 1e-9)
            and upper <= (oracle - static).max() + TOL):
        raise ArithmeticError(f"Independent stopping checks failed for {name}")
    summary = dict(
        case=name, n=case.n, m=case.m, b=case.b, lo=case.lo, hi=case.hi,
        B=case.B, feedback_cap=cap, fixed_k=case.k, static_slots=slots,
        static_regret=(oracle - static).max(), fixed_k_regret=fixed_risk,
        stopping_regret=upper, stopping_lower_bound=lower,
        certificate_gap=upper - lower, raw_lp_value=value,
        raw_lp_violation=residual, probability_error=mass_error,
        risk_error=error, min_mean_draws=draws.min(), max_mean_draws=draws.max(),
        min_mean_observed_prefix=observed.min(), max_mean_observed_prefix=observed.max(),
    )
    risks = [
        dict(case=name, x=int(x[i]), reference=oracle[i],
             static_hits=static[i], fixed_k_hits=fixed_hits[i], stopping_hits=hits[i],
             static_regret=oracle[i] - static[i], fixed_k_regret=oracle[i] - fixed_hits[i],
             stopping_regret=risk[i], mean_first_cell_draws=draws[i],
             mean_observed_prefix=observed[i], dual_prior=prior[i])
        for i in range(len(x))
    ]
    states = [
        dict(case=name, t=t, h=h, reach_fraction=u[t][h],
             continue_fraction=z[t][h],
             stopping_continue_one=policy[t][h] if t < cap else 0.0,
             stopping_continue_all=policy[t][h] if t == cap else 0.0,
             fixed_k_continue_all=fixed_p[h] if t == case.k else "")
        for t in range(cap + 1) for h in range(t + 1)
    ]
    return summary, risks, states


def run(out):
    """Write both full studies and the ten-label pilot to three stopping*.csv files."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, risks, states = [], [], []
    for case, cap in [(c, c.n) for c in CASES] + [(CASES[0], 10)]:
        summary, scenario_rows, state_rows = evaluate(case, cap)
        summaries.append(summary)
        risks.extend(scenario_rows)
        states.extend(state_rows)
    for name, rows in (("summary", summaries), ("risks", risks), ("states", states)):
        with (out / f"stopping_{name}.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
