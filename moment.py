"""Test the zero-value theorem against a full-state minimax LP and a Bayes rule."""
from fractions import Fraction as Q
from math import prod, comb
import numpy as np
from scipy.optimize import linprog
from core import write, hg, channel

PILOT = (73,1267,350,0,73)
SMALL = (8,8,6,2,4)


def static(case):
    n,N,T,L,U = case
    assert 0<=L<U<=n<=N and 0<=T-U<=T-L<=N
    lo,hi = (Q(x,n)-Q(T-x,N) for x in (L,U))
    assert lo < 0 < hi
    t = n*hi/(hi-lo)
    return t,-lo*t


def first_failure(case):
    n,N,T,L,U = case
    w = static(case)[0]/n
    null = Q(1)
    for s in range(1,min(n,4)+1):
        r = s-1
        null *= Q((n-r)*(T-r),n+N-r)
        fact = lambda x: prod(x-i for i in range(s))
        if w*fact(L)+(1-w)*fact(U)!=null:
            return s
    # If four agree, the degree-four squared polynomial forces identical support.
    return 0


def predict(case,k,m,fp,fn):
    t,R = static(case)
    if k>=t:
        return "boundary_or_outside"
    s = first_failure(case)
    return "strict" if s and s<=m+1 and abs(1-fp-fn)>1e-13 else "zero"


def design(case,k,m,fp,fn):
    # Integrate over ALL k purchased hits prior to delay or reporting noise.
    # This differs from the reduced law in the proof and the replay evaluator.
    n,N,T,L,U = case
    assert 0<=m<=k<=n
    x = np.arange(L,U+1)
    c = (T-x)/N
    d = x/n-c
    h = np.arange(k+1)
    q = np.vstack([hg(n,a,k) for a in x])
    signal = np.vstack([hg(k,v,m) for v in h])@channel(m,fp,fn)
    slope = (q*(x[:,None]-h-(n-k)*c[:,None]))@signal
    base = n*np.maximum(d,0)-k*d
    return base, slope


def solve(case,k,m,fp=0.,fn=0.):
    n,N,T,L,U = case
    base, A = design(case,k,m,fp,fn)
    lp = linprog(np.r_[np.zeros(m+1),1.],A_ub=np.c_[-A,-np.ones(len(base))],
                 b_ub=-base,bounds=[(0.,1.)]*(m+1)+[(None,None)],method="highs",
                 options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    if not lp.success:
        raise RuntimeError(lp.message)
    policy = np.clip(lp.x[:-1],0,1)
    loss = base-A@policy
    prior = np.maximum(-lp.ineqlin.marginals,0)
    prior /= prior.sum()
    lower = prior@base-np.maximum(prior@A,0).sum()
    assert -1e-8<=loss.max()-lower<=2e-6
    t,R = static(case)
    blind_t = max(float(t),k)
    blind = (base-A@np.full(m+1,(blind_t-k)/max(n-k,1))).max()
    assert loss.max()<=blind+1e-7
    # Uniform-x Bayesian comparator is optimal for its own prior, not minimax.
    bayes = (A.mean(0)>1e-13).astype(float)
    bayes_loss = base-A@bayes
    assert bayes_loss.mean()<=loss.mean()+1e-8
    pred = predict(case,k,m,fp,fn)
    if pred=="zero":
        assert abs(float(R)-loss.max())<1e-7
    if pred=="strict":
        assert loss.max()<=float(R)+1e-7
    gap = float(R)-loss.max()
    return dict(n=n,N=N,T=T,L=L,U=U,k=k,m=m,fp=fp,fn=fn,t_star=float(t),
                first_mismatch=first_failure(case),theorem=pred,static=float(R),
                blind=blind,adaptive=loss.max(),dual_lower=lower,net=gap,
                information=blind-loss.max(),bayes_worst=bayes_loss.max(),
                bayes_mean=bayes_loss.mean(),adaptive_mean=loss.mean(),
                numerical_resolution="tiny" if pred=="strict" and gap<1e-7 else "ok"), policy,loss


def validate(case,m):
    """Independent exact test of weighted endpoint slope for noiseless m reports."""
    n,N,T,L,U = case
    w = static(case)[0]/n
    def a(x,h):
        q = Q(comb(x,h)*comb(n-x,m-h),comb(n,m))
        return q*(Q(x-h,n-m)-Q(T-x,N))
    equal = all(w*a(L,h)+(1-w)*a(U,h)==0 for h in range(m+1))
    assert equal == (predict(case,m,m,0,0)=="zero")


def grids(max_n):
    for n in range(2,max_n+1):
        for N in range(n,max_n+1):
            for T in range(1,n+N):
                for L in range(max(0,T-N),n+1):
                    if L*(n+N)>=n*T:
                        break
                    for U in range(n*T//(n+N)+1,min(n,T)+1):
                        yield (n,N,T,L,U)


def run(out,full,seed):
    rows,plans,checks = [],[],[]
    for tag,c in (("pilot",PILOT),("counterexample",SMALL)):
        n = c[0]
        for k in range(n+1):
            channels = [(k,0.,0.)]
            if k and (k in (1,2,3,9,10) or full):
                channels += [(0,0.,0.), (k//2,0.,0.),(k,.1,.1),(k,.05,.2),
                             (k,.2,.05),(k,.5,.5),(k,.7,.6)]
            for m,fp,fn in dict.fromkeys(channels):
                row,w,r = solve(c,k,m,fp,fn)
                rows.append(dict(instance=tag,**row))
                for z,p in enumerate(w):
                    plans.append(dict(instance=tag,k=k,m=m,fp=fp,fn=fn,z=z,
                                      additional_11=(n-k)*p))
    rng = np.random.default_rng([seed,368])
    count = 0
    for c in grids(11 if full else 6):
        t,_ = static(c)
        for m in range(1,c[0]):
            if m>=t:
                break
            validate(c,m)
            count += 1
            if rng.random()<(.018 if full else .15):
                k = rng.integers(m,int(np.ceil(float(t))))
                f,g = ((0.,0.),(.15,.03),(.5,.5),(.8,.6))[rng.integers(4)]
                row,_,_ = solve(c,int(k),m,f,g)
                checks.append(row)
    write(out/"moments.csv",rows)
    write(out/"responses.csv",plans)
    write(out/"moment_lp_checks.csv",checks)
    write(out/"moment_verification.csv",[dict(max_capacity=11 if full else 6,
          exact_checks=count,lp_checks=len(checks),below_tolerance=sum(
          row["numerical_resolution"]=="tiny" for row in checks))])
    best = min((r for r in rows if r["instance"]=="pilot" and
                r["k"]==r["m"] and r["fp"]==r["fn"]==0),key=lambda r:r["adaptive"])
    assert best["k"]==9 and abs(best["adaptive"]-2.48618785)<1e-6
