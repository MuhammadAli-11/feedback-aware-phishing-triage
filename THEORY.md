# When can an early review change the guarantee?

Technical working notes for independent verification · 1 January 2027

The central claim concerns an **optimal** two-stage rule with known margins. Section 6 concerns a **specified** historical scoring rule. A zero effect in either setting need not imply zero effect in the other.

## 1 · What is hidden?

Two detectors create four groups $11,10,01,00$ of known sizes $n_i$. Let $M$ be the number of positives, and let $a,b$ be the two true-positive counts. In the controlled analysis these margins are fixed and known. Only the overlap $x$ of correctly detected positives is unknown. Standard [three-way table bounds](https://www.math.ucdavis.edu/~deloera/MISC/LA-BIBLIO/trunk/Fienberg/Fienberg8.pdf#page=4) give

$$
y(x)=(x,a-x,b-x,M-a-b+x),\quad
L=\max(0,a-n_{10},b-n_{01},a+b-M),\quad
U=\min(n_{11},a,b,n_{00}+a+b-M).
$$

Require $L\le U$ and integer counts. Write $p_i(x)=y_i(x)/n_i$ and omit empty cells. For budget $B$, the static rate reference is

$$
F(x)=\max_{0\le t\le n,\ \sum_i t_i=B}p(x)^\top t.
$$

It knows group rates and chooses uniform items within each group. It never sees individual identities. A fractional vector of expected allocations is implementable. If two coordinates are fractional one can move in opposite directions until one is integral, so all vertices are integral. A lottery over vertices preserves the budget on every run.

Nature fixes $x$ before sampling. The objective is to minimize $\max_x\{F(x)-E_x[\text{positives reviewed}]\}$. The maximum follows the expectation. This differs from maximizing the minimum yield. An adaptive policy may beat the static reference at a particular state by exploiting depletion.

The static rule ignores current labels. A blind rule must first buy $k$ uniform reviews from group $j$ and then ignore the reports. The adaptive rule makes the same purchase and may decide after the reports. Let the respective optimal worst regrets be $V_0,V_b,V_a$. Necessarily $V_b\ge V_0$ and $V_a\le V_b$. The net improvement is

$$
V_0-V_a=(V_b-V_a)-(V_b-V_0).
$$

Only the first difference on the right measures the value of reports holding purchases fixed.

## 2 · A two-cell equality test

Let the audited cell have size $n$, the fallback size $N$, and let $n\le B\le N$. Their positive counts are $x,T-x$ for consecutive integers $L$ to $U$. Any other groups must be weakly dominated by the fallback, state by state, and remain unqueried. Define

$$
d_x=x/n-(T-x)/N,\quad d_L<0<d_U,\quad
w=\frac{d_U}{d_U-d_L},\quad t^*=nw,\quad R^*=-t^*d_L.
$$

For a fixed total of $t$ audited-cell reviews the state loss is $n[d_x]_+-td_x$. Its worst value is at an endpoint. Equating the two losses gives $t^*$ and $V_0=R^*$. For $k\le t^*$, $V_b=R^*$ too.

Buy $k<t^*$ reviews up front. Among them a fixed $m\le k$ are timely, selected uniformly independently of labels. Each timely report is generated independently with false-positive probability $f$ and false-negative probability $g$. The second stage observes only the reported positive count $Z$, with known channel. Allow all randomized continuations, including nonmonotone ones. All $k$ true outcomes count toward yield.

**Theorem.** Let $X$ take values $L,U$ with probabilities $w,1-w$. Let $W$ be the number of successes in $n$ draws without replacement from $n+N$ items with $T$ successes. Write $(u)_s$ for the falling factorial of order $s$, with $(u)_0=1$.

If $m=0$ or $1-f-g=0$, there is no strict improvement. Otherwise

$$
\boxed{\quad V_a=R^*\quad\Longleftrightarrow\quad
E[(X)_s]=E[(W)_s]\quad\text{for every }1\le s\le m+1.\quad}
$$

If any equality fails, $V_a<R^*$. The endpoint mixture is a proof device. The decision maker does not have to believe a prior. The reference law may put mass outside the feasible interval.

### Proof

**Step A.** Let $G$ be the number of true successes among the $m$ timely reviews, and $H$ among all $k$. At fixed $x,G$ the remaining $n-m$ items are exchangeable. Consequently

$$
E[(x-H)/(n-k)\mid x,G,Z]=(x-G)/(n-m).
$$

For each report $z$ define $A_x(z)=E_x[1_{\{Z=z\}}D_x(G)]$ where $D_x(G)=(x-G)/(n-m)-(T-x)/N$. Then $\sum_z A_x(z)=d_x$. For a response choosing total expected audited-cell count $t(z)\in[k,n]$, the gain over the constant $t^*$ is $A_x^\top(t-t^*\mathbf1)$. This follows by conditioning on the purchased sample. The purchased hits cancel exactly.

**Step B.** Set $S=wA_L+(1-w)A_U$. If $S=0$, weighted endpoint loss is $R^*$ for every continuation. The constant rule attains it. If $S\ne0$, take

$$
c=\frac{(A_L-A_U)^\top S}{d_L-d_U},\qquad t=t^*\mathbf1+\epsilon(S-c\mathbf1).
$$

The endpoint gains coincide, and their weighted mean is $\epsilon\|S\|^2$ since $wd_L+(1-w)d_U=0$. The strict inequalities $k<t^*<n$ allow a small positive $\epsilon$. All finitely many interior states have strict slack under the constant rule, so the same sufficiently small perturbation improves the maximum. This establishes the test $S=0$. With no informative reports $A_x$ is a common probability vector times $d_x$.

**Step C.** The functions $(z)_r$, $0\le r\le m$, span all functions on the report counts by triangularity. Thus $S=0$ iff $E[(Z)_r D_X(G)]=0$ for all these $r$ under the endpoint mixture. Put $\delta=1-f-g$. Summing over ordered distinct reported positions gives

$$
E[(Z)_r\mid G]=\sum_{i=0}^r {r\choose i}(m-i)_{r-i} f^{r-i}\delta^i(G)_i.
$$

This transformation has diagonal $\delta^r$, hence is invertible for $\delta\ne0$. Replace $Z$ by $G$ in all the zero conditions. The size of $\delta$ can still have a very large effect on the gain.

**Step D.** For $r\le m$, use $E[(G)_r\mid X]=(m)_r(X)_r/(n)_r$ and $u(u)_r=(u)_{r+1}+r(u)_r$. In particular

$$
E[(G)_r (X-G)/(n-m)\mid X] =
\frac{(m)_r}{(n)_r}(X)_r\frac{X-r}{n-r}.
$$

Equating the two remaining rates after weighting gives

$$
E[(X)_{r+1}]=\frac{(n-r)(T-r)}{n+N-r}\,E[(X)_r].
$$

Starting with moment zero equal to one, this is exactly the recurrence of $(n)_s(T)_s/(n+N)_s$, the factorial moments of $W$. This proves both directions.

### Consequences and limits

* The means already agree at $\mu=nT/(n+N)$. One timely informative label has zero value exactly when $(\mu-L)(U-\mu)=nNT(n+N-T)/[(n+N)^2(n+N-1)]$.
* Three timely informative labels suffice for a strict gain when $W$ has at least three support points and $k<t^*$. Otherwise matching through degree four would give $E[(W-L)^2(W-U)^2]=0$, which is impossible.
* When $L=0$, every forced audit loses at least $-kd_L$ at that endpoint. For $k\ge t^*$ using only the fallback after the audit attains that worst loss. This last claim can fail for $L>0$ because the remaining audited cell can improve after sampling.
* Missingness correlated with labels, heterogeneous analyst errors, uncertain margins, multiple audited cells, unequal costs and feedback before the initial k are outside the theorem. In particular a tiny nonzero gain need not justify waiting for reports.

## 3 · An exact counterexample and a positive control

Use sizes $(8,10,8,10)$, $M=8,a=4,b=6,B=8$. The feasible states are $2,3,4$. The fallback 01 has rate at least $1/4$, above the other two unaudited groups. Here $t^*=4$, $R^*=1$. The endpoint distribution is equally split between 2 and 4. It matches the first three moments of the symmetric hypergeometric with population 16, six successes and eight draws. Both distributions have mean 3 and variance 1. With perfect immediate reports, one and two reviews buy zero improvement. A third gives strict improvement.

For $k=3$ the endpoint coefficient rows, scaled by 280, are $(-10,-45,-15,0)$ and $(11,42,18,-1)$. Take **an additional** $140/33$ reviews from 11 if exactly two are positive and zero otherwise. This means four additional reviews with probability $25/33$ and five with probability $8/33$. The state losses are $(43/44,35/176,43/44)$. Mixing the low and high endpoints with weights $6/11,5/11$ makes every continuation coefficient nonpositive and gives lower bound $43/44$. Thus this rule is optimal. With three hits the remaining group has been depleted, explaining the nonmonotone decision.

The larger illustrative queue has sizes $(73,512,1267,48148)$, $M=500,a=90,b=350,B=500$. All states from 0 to 73 are feasible. The 01 group dominates 10 and 00. The endpoint law has maximal variance on the full support, strictly above that of $W$ because $W$ assigns interior mass. Any informative report suffices for some strict improvement for $1\le k\le53$ since $t^*\approx53.933$. No forced $k\ge54$ can strictly improve. This establishes existence, without prescribing the best k.

## 4 · Four-cell extension

Let $F$ be nonaffine on the feasible interval and fix any optimal blind total $t$ with $t_j\ge k$. Write $u=t-ke_j$ for the blind continuation, $c=n-ke_j$ for remaining capacities and $E$ for the endpoint states at which its loss is maximal. The oracle is a maximum of affine functions. A convex function attaining its endpoint chord at an interior point is affine throughout. Thus every interior state has strictly smaller loss for the blind optimum.

For any report $z$ let $C_x(z)=E_x[1_{\{Z=z\}}p^{\rm rem}(x,H)]$, a vector of probability-weighted remaining rates. The buyer can never assign a second review to a removed item. Empty cells have zero capacity. Then $V_a=V_b$ **iff** there exists a weight $\lambda$ on $L$, with $1-\lambda$ on $U$, supported on $E$, such that for every $z$ and every pair $i,l$ with $u_i>0$ and $u_l<c_l$,

$$
\lambda(C_{L,i}(z)-C_{L,l}(z))+(1-\lambda)(C_{U,i}(z)-C_{U,l}(z))\ge0.
$$

**Proof.** Equality makes the blind policy optimal in the finite minimax game of report-indexed integral allocations. A least favorable distribution paired with this optimum must concentrate on its worst states. Given that distribution, optimal continuation separates by report, and exchanging one marginal unit cannot increase weighted yield. Those exchanges are sufficient because the only constraints are a sum and box bounds. Conversely a weight passing all exchanges makes the blind rule optimal against that mixture, certifying the lower bound $V_b$. Intersecting linear inequalities in a scalar suffices. For an affine oracle the support argument need not apply. Numerical tests should flag near-degeneracy. Use a separate comparison with $V_0$ before claiming a net gain.

## 5 · Randomized audit sizes and sequential feedback

For an ex ante lottery, nature fixes $x$ before $K$ is drawn. Let $w_k=P(K=k)$, and let $v_{kh}$ be $w_k$ times the conditional probability of buying the rest of 11 after $h$ hits. Impose $\sum_k w_k=1$ and $0\le v_{kh}\le w_k$. With $c_x=(T-x)/N$ the gain against immediately buying only the fallback is

$$
\sum_k w_k k d_x+\sum_{k,h}v_{kh}q_x(k,h)\big[x-h-(n-k)c_x\big].
$$

Optimize the worst regret using these linear variables. This jointly optimizes the size distribution and conditional actions. Mixing independently optimized fixed-k policies need not attain this value. Against a candidate least-favorable mixture, maximizing the weighted payoff over branches and then sizes gives a dual check.

### Sequential comparison

Allow purchases from 11 one by one with exact immediate feedback until stopping irreversibly for 01. In the two-cell setting, let $u_{t,h}$ be the fraction of ordered binary prefixes of length $t$ with $h$ hits that reach that state, averaging policy randomization. Let $z_{t,h}$ be the fraction that continue, $0\le z\le u$, $u_{0,0}=1$. Counting the two possible last labels yields

$$
u_{t+1,h}=\big((t+1-h)z_{t,h}+h z_{t,h-1}\big)/(t+1).
$$

Use zero for missing indices. Every prefix of a given count has the same probability conditional on that count under every state. Hence a Markov continuation probability $z/u$ reproduces these fractions. If $q_x(t,h)$ is the hypergeometric count probability, the LP minimizes an upper bound on each loss

$$
n[d_x]_+ - \sum_{0\le t<n,\ 0\le h\le t} q_x(t,h) z_{t,h}
\left(\frac{x-h}{n-t}-\frac{T-x}{N}\right).
$$

Each next review replaces one fallback review. This contains all fixed-k two-cell rules with perfect feedback, excludes returning from the fallback, and requires many possible feedback rounds. A separate backward optimization against a state mixture supplies a lower bound. For an information cap $c<n$, include the one-step terms only up to $t=c-1$. At $t=c$, allocate either all remaining 11 or none, so the final coefficient becomes $q_x(c,h)[x-h-(n-c)(T-x)/N]$. There is no observation after this terminal decision. This gives a comparison at the same maximum number of observed labels. Sequential access can still require more rounds of waiting.

## 6 · What the historical replay can actually diagnose

For any fixed realized table, let $p$ denote true initial rates. Freeze a historical ranking with expected allocation $v$. Purchase k from j, then let $u_0$ be the allocation ignoring the reports and $u(Z)$ be the updated remaining allocation. All are counts, possibly fractional from ties. Only j's score changes. Write $H$ for the k true hits. The expected change against frozen splits exactly into three terms

$$
\underbrace{(ke_j+u_0-v)^\top p}_{\text{forced allocation}}
+\underbrace{(E[u(Z)]-u_0)^\top p}_{\text{reranking at original rates}}
-\underbrace{\frac{\mathrm{Cov}(u_j(Z),H)}{n_j-k}}_{\text{depletion}}.
$$

This follows from $p_j^{\rm rem}=p_j-(H-kp_j)/(n_j-k)$ by expansion. At exhaustion omit the last term. With timely count $G$ replace $H,k$ in the covariance fraction by $G,m$ using Step A. The first term is signed. It vanishes if the total blind plan equals frozen. The last two terms measure exactly the effect of using the same purchased reports.

For a nondecreasing update and $f+g\le1$, couple a timely sample with one extra true positive by flipping one negative and using the same reporting uniforms. The report count is stochastically increasing, hence $\mathrm{Cov}(u_j(Z),G)\ge0$ by the independent-copy covariance identity. If the frozen ranking is already optimal at the true rates, no such monotone one-cell update can improve in expectation. Indeed the combined first two terms compare a feasible static allocation to an optimal one. This argument does not extend to the nonmonotone optimum in Section 3.

For clean immediate reports, summation by parts gives another check. Write $s(h)=u_j(h)$, $y=y_j$, $n=n_j$. Then

$$
\mathrm{Cov}(s(H),H)= E[(y-H)(k-H)(s(H+1)-s(H))]/n.
$$

Use the adjacent-mass relation $(y-h)(k-h)q_h=(h+1)(n-y-k+h+1)q_{h+1}$ and shift the index. Only changes at a decision boundary contribute. Report action-change probability alongside effect size. A constant action can coexist with perfectly informative labels. An update can also switch often and be systematically wrong.
