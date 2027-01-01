"""Evaluation of frozen classifier outputs, with an optional local fresh cohort."""
import csv
from pathlib import Path
import numpy as np
from core import analyze,plan,write
from replay import DATA,table,prior,intervals,METRICS

NAMES = ("Seed","Gen","Val","trec5","trec6","trec7","MeAJOR")


def fresh(path):
    """One model pair per file. No automatic fitting, data upload or text fields."""
    parts = {"cal":[],"test":[]}
    groups,labels,items = {},{},set()
    with path.open(newline="",encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames!=["part","item_id","group_id","y","score_a","score_b"]:
            raise ValueError("Wrong CSV columns or order")
        for r in reader:
            if None in r or any(v is None or not v.strip() or v.strip()!=v for v in r.values()):
                raise ValueError("Missing or malformed entry")
            p,item,g = r["part"],r["item_id"],r["group_id"]
            if p not in parts or item in items or groups.setdefault(g,p)!=p:
                raise ValueError("ID reuse, invalid part or cross-split group")
            items.add(item)
            y = int(r["y"])
            a,b = float(r["score_a"]),float(r["score_b"])
            if y not in (0,1) or not(0<=a<=1 and 0<=b<=1) or labels.setdefault(g,y)!=y:
                raise ValueError("Expect one binary outcome per group and scores in [0,1]")
            parts[p].append((g,y,a,b))
    ix = {g:i for i,g in enumerate(sorted(groups))}
    def convert(p):
        rows = parts[p]
        if len(rows)<20 or len({r[0] for r in rows})<2:
            raise ValueError("Supply at least 20 rows and two groups in each split")
        return np.array([(ix[g],y,a,b) for g,y,a,b in rows],dtype=float)
    return convert("cal"),convert("test")


def encode(a):
    assert a.ndim==2 and a.shape[1]==4 and np.isfinite(a).all()
    assert np.isin(a[:,1],(0,1)).all() and ((a[:,2:]>=0)&(a[:,2:]<=1)).all()
    return 2*(a[:,2]<.5).astype(int)+(a[:,3]<.5).astype(int),a[:,1].astype(int)


def groups(a):
    c,y = encode(a)
    unique,idx = np.unique(a[:,0],return_inverse=True)
    # Sufficient statistics by cluster. Collapse identical vectors, then draw
    # their multiplicities. This gives exactly the standard cluster bootstrap.
    row = np.bincount(idx*8+4*y+c,minlength=len(unique)*8).reshape(-1,8)
    u,count = np.unique(row,axis=0,return_counts=True)
    return len(unique),u,count/count.sum()


def sample(g,rng):
    length,row,p = g
    d = rng.multinomial(length,p)@row
    return d[:4]+d[4:],d[4:]


def rank(score,y,budget):
    # Uniform inclusion among exact score ties at the cutoff.
    cutoff = np.partition(score,len(y)-budget)[-budget]
    above = score>cutoff
    return y[above].sum()+(budget-int(above.sum()))*y[score==cutoff].mean()


def cohorts(path=None):
    if path:
        yield "user","fresh",*fresh(path)
        return
    with np.load(DATA/"scores.npz",allow_pickle=False) as f:
        for train in ("Seed","Gen"):
            cal = f[train+"_cal"]
            for name in NAMES:
                if name=="MeAJOR":
                    a = np.concatenate([f[train+"_trec"+str(i)] for i in (5,6,7)])
                    assert len(a)==len(np.unique(a[:,0]))==68896
                else:
                    a = f[train+"_"+name]
                if name in ("Seed","Gen","Val"):
                    assert not np.intersect1d(cal[:,0],a[:,0]).size
                yield train,name,cal,a


def scenarios(full):
    # Only the first row is primary. Vary one factor at a time.
    main = (.10,0,10,10,0.,0.,10.)
    yield "primary",main
    if not full:
        yield "no_reports",(.10,0,10,0,0.,0.,10.)
        return
    grid = [(.01,.05,.20,.30),(1,2,3),(1,5,20,50),(0,1,3,5),(),(),(1.,50.,100.)]
    for i,vs in enumerate(grid):
        for v in vs:
            setting = list(main)
            setting[i] = v
            if i==2:
                setting[3] = v
            yield ("fraction","group","k","timely","fp","fn","tau")[i]+"_"+str(v),tuple(setting)
    for f,g in ((.1,.1),(.05,.2),(.2,.05),(.5,.5)):
        yield f"error_{f}_{g}",(.10,0,10,10,f,g,10.)


def run(out,full,seed,path=None):
    detail,controls,limits,raw = [],[],[],[]
    reps = 2000 if full else 24
    for num,(train,name,cal,a) in enumerate(cohorts(path)):
        c,y = encode(a)
        n,t = table(c,y)
        mu = prior(*encode(cal))
        tag = dict(train=train,target=name)
        for label,(f,j,k,m,fp,fn,tau) in scenarios(full):
            b = max(1,int(len(a)*f))
            stats = analyze(n,t,mu,b,k,m,fp,fn,tau,j)
            detail.append(dict(**tag,scenario=label,fraction=f,cell=("11","10","01","00")[j],
                           k_requested=k,m_requested=m,fp=fp,fn=fn,tau=tau,
                           **{f"n{i}":v for i,v in enumerate(n)},**{f"y{i}":v for i,v in enumerate(t)},
                           **{f"mu{i}":v for i,v in enumerate(mu)},**stats))
        b = max(1,len(a)//10)
        scores = a[:,2:]
        controls.append(dict(**tag,budget=b,
                     score_a=rank(scores[:,0],y,b),score_b=rank(scores[:,1],y,b),
                     score_mean=rank(scores.mean(1),y,b),
                     votes=plan(n,[2.,1.,1.,0.],b)@(t/np.maximum(1,n)),
                     uniform=b*y.mean(),frozen=plan(n,mu,b)@(t/np.maximum(1,n))))
        gc,gt = groups(cal),groups(a)
        batches = []
        rng = np.random.default_rng([seed,355,num])
        for rep in range(reps):
            cn,cy = sample(gc,rng)
            tn,ty = sample(gt,rng)
            d = analyze(tn,ty,(cy+1)/(cn+2),max(1,int(tn.sum())//10))
            row = {key:d[key] for key in METRICS}
            raw.append(dict(**tag,rep=rep,**row))
            batches.append(row)
        limits.append(dict(**tag,cal_groups=gc[0],target_groups=gt[0],reps=reps,**intervals(batches)))
    write(out/"score_effects.csv",detail)
    write(out/"score_controls.csv",controls)
    write(out/"cluster_intervals.csv",limits)
    write(out/"cluster_draws.csv",raw)
