"""Exact one-group feedback calculations. No training or remote access."""
from functools import lru_cache
from math import comb
import csv
import numpy as np


def write(file, rows):
    it = iter(rows)
    first = next(it)
    with file.open("w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(first), lineterminator="\n")
        w.writeheader()
        w.writerow(first)
        w.writerows(it)


def hg(n,y,k):
    # comb returns zero when the lower argument exceeds the upper.
    n,y,k = map(int,(n,y,k))
    assert 0<=k<=n and 0<=y<=n
    den = comb(n,k)
    return np.array([comb(y,h)*comb(n-y,k-h)/den for h in range(k+1)])


@lru_cache(None)
def channel(m, fp, fn):
    assert 0 <= fp <= 1 and 0 <= fn <= 1 and m >= 0
    def law(a,p):
        return np.array([comb(a,i)*p**i*(1-p)**(a-i) for i in range(a+1)])
    mat = np.vstack([np.convolve(law(i,1-fn),law(m-i,fp)) for i in range(m+1)])
    assert np.allclose(mat.sum(1),1)
    mat.flags.writeable = False
    return mat


def plan(n, score, b):
    """Expected group counts under uniform item tie-breaking. Vectorized by report."""
    s = np.asarray(score, dtype=float)
    assert 0<=b<=n.sum() and (n>=0).all() and s.shape[-1]==len(n)
    q = s[..., :, None]
    higher = (s[...,None,:] > q) @ n
    tied = (s[...,None,:] == q) @ n
    return n*np.clip((b-higher)/np.maximum(tied,1),0.,1.)


def response(n, mu, b, j, k, m, tau):
    """Selector sees sizes and historical rates. Each row indexes a possible report count."""
    assert 0<=m<=k<=min(int(n[j]),b) and tau>0
    left = n.copy()
    left[j] -= k
    old = plan(left,mu,b-k)
    score = np.tile(mu.astype(float),(m+1,1))
    if m:
        score[:,j] = (tau*mu[j]+np.arange(m+1))/(tau+m)
    after = plan(left,score,b-k)
    return old, after


def analyze(n,y,mu,b,k=10,m=None,fp=0.,fn=0.,tau=10.,j=0):
    """Evaluate a precommitted rule. y is simulator-only, including for the reference."""
    k = int(min(k,n[j],b))
    m = k if m is None else min(m,k)
    v = plan(n,mu,b)
    old,a = response(n,mu,b,j,k,m,tau)
    p = y/np.maximum(1,n)
    frozen = v@p
    ref = plan(n,p,b)@p
    bought = k*p[j]
    prior = bought+old@p
    mass = hg(n[j],y[j],m)
    g = np.arange(m+1)
    trans = channel(m,fp,fn)
    z = mass@trans
    expected = z@a
    active = np.max(np.abs(a-old),axis=1)>1e-9
    change = z@active
    rerank = (expected-old)@p
    cov = (mass*(g-m*p[j]))@(trans@a[:,j])
    dep = cov/max(1,n[j]-m)
    hits = prior+rerank-dep
    # Direct conditional expectation over the true timely count. Purchased but
    # late reviews are exchangeable with the remaining inventory given G.
    remaining = (y[j]-g)/max(1,n[j]-m)
    check = bought + mass@(trans@(a@p)+(remaining-p[j])*(trans@a[:,j]))
    assert abs(check-hits) < 2e-8 and -1e-8<=hits<=min(b,y.sum())+1e-8
    assert np.max(abs(a.sum(axis=1)+k-b))<1e-8 and ref>=frozen-1e-8
    if fp+fn<=1:
        assert dep>=-1e-9
    if m==k and fp==fn==0 and m:
        stein = (mass[:-1]*(y[j]-g[:-1])*(k-g[:-1]))@np.diff(a[:,j])/n[j]
        assert abs(stein-cov)<1e-7
    return dict(budget=int(b),bought=k,timely=m,frozen=frozen,reference=ref,
                static_headroom=ref-frozen,blind=prior,updated=hits,forced=prior-frozen,
                rerank=rerank,depletion=dep,vs_blind=hits-prior,vs_frozen=hits-frozen,
                p_change=change,can_change=int(np.any(active)),positives=int(y.sum()))
