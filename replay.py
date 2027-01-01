"""Finite tables for the original/rewrite study. Use one variant per test parent."""
from pathlib import Path
import numpy as np
from core import analyze,write

DATA = Path(__file__).resolve().parent/"data"
METRICS = ("vs_frozen","vs_blind","forced","rerank","depletion","p_change","static_headroom")


def corpus():
    with np.load(DATA/"counts.npz",allow_pickle=False) as f:
        rows = {k:f[k].astype(np.int64) for k in f.files}
    y = rows["basic_original"][:,4:].sum(1)
    assert np.isin(y,(0,1)).all() and y.sum()==1126
    for name,t in rows.items():
        many = 1 if name.endswith("original") else 6
        assert t.shape==(3300,8) and (t[:,:4].sum(1)==many).all()
        assert (t[:,4:]==t[:,:4]*y[:,None]).all()
    return rows,y


def table(c,y):
    return np.bincount(c,minlength=4), np.bincount(c[y==1],minlength=4)


def prior(c,y):
    n,h = table(c,y)
    return (h+1)/(n+2)


def mean(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}


def intervals(rows,keys=METRICS):
    result = {}
    for k in keys:
        v = np.array([r[k] for r in rows])
        result[k+"_low"],result[k+"_median"],result[k+"_high"] = np.quantile(v,[.025,.5,.975])
    return result


def variants(cdf,rng):
    return (rng.integers(6,size=(len(cdf),1))>=cdf).sum(1)


def replay(out,seed,splits,draws):
    """Match v1 seeds exactly for variant choice and integrate over audit purchases."""
    rows,y = corpus()
    bysplit = []
    totals = {}
    for split in range(splits):
        perm = np.random.default_rng([seed,split,0]).permutation(3300)
        cal,ix = perm[:1650],perm[1650:]
        assert np.intersect1d(cal,ix).size==0
        for i,mode in enumerate(("basic","full")):
            c = rows[mode+"_original"][:,:4].argmax(1)
            cdf = rows[mode+"_rephrased"][ix,:4].cumsum(1)
            mu = prior(c[cal],y[cal])
            unedited = analyze(*table(c[ix],y[ix]),mu,500)
            updated = []
            for draw in range(draws):
                rng = np.random.default_rng([seed,split,1,i,draw])
                updated.append(analyze(*table(variants(cdf,rng),y[ix]),mu,500))
            for name,r in (("original",unedited),("rewrite",mean(updated))):
                bysplit.append(dict(split=split,mode=mode,dataset=name,**r))
                totals.setdefault((mode,name),[]).append(r)
    write(out/"replay_splits.csv",bysplit)
    write(out/"replay_summary.csv",[dict(mode=k[0],dataset=k[1],splits=splits,
          variant_draws_per_split=draws if k[1]=="rewrite" else 1,**mean(t)) for k,t in totals.items()])


def bootstrap(out,full,seed):
    """Fixed split 0. Resample whole parents, separately within calibration and test.
    Use a common parent sample across modes. Each parent gets one variant per mode
    within a replicate. Repeated copies of a parent share that variant.
    """
    rows,y = corpus()
    perm = np.random.default_rng([seed,0,0]).permutation(3300)
    cal,ix = perm[:1650],perm[1650:]
    reps = 2000 if full else 32
    records = []
    agg = {}
    for rep in range(reps):
        rng = np.random.default_rng([seed,601,rep])
        a = rng.choice(cal,len(cal))
        w = rng.integers(len(ix),size=len(ix))
        for i,mode in enumerate(("basic","full")):
            c = rows[mode+"_original"][:,:4].argmax(1)
            cdf = rows[mode+"_rephrased"][ix,:4].cumsum(1)
            mu = prior(c[a],y[a])
            vr = variants(cdf,np.random.default_rng([seed,602,rep,i]))
            pair = []
            for name,cells in (("original",c[ix]),("rewrite",vr)):
                r = analyze(*table(cells[w],y[ix[w]]),mu,500)
                d = {k:r[k] for k in METRICS}
                pair.append(d)
                records.append(dict(mode=mode,rep=rep,dataset=name,**d))
                agg.setdefault((mode,name),[]).append(d)
            diff = {k:pair[1][k]-pair[0][k] for k in METRICS}
            agg.setdefault((mode,"rewrite_minus_original"),[]).append(diff)
    write(out/"parent_draws.csv",records)
    write(out/"parent_intervals.csv",[dict(mode=k[0],dataset=k[1],split=0,reps=reps,
          **intervals(v)) for k,v in agg.items()])


def run(out,full,seed):
    replay(out,seed,20 if full else 2,200 if full else 4)
    bootstrap(out,full,seed)
