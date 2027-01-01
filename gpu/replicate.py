"""GPU cross-checks for the two-cell example and the repeated synthetic queues.

Run after the full Python suite, using a Modal session with an existing login:
python gpu/replicate.py runs/full gpu-results
For a small local CPU test with PyTorch present append --cpu-test.
No real messages, classifier scores, parent counts or labels leave this machine.
"""
from pathlib import Path
import argparse
import csv
import json
import hashlib
import time


def inputs(root):
    """Only numeric policies and synthetic trajectory totals enter the remote call."""
    def read(module,table):
        file = root/module/(module+"_"+table+".csv")
        mark = json.loads((file.parent/"done.json").read_text())
        assert hashlib.sha256(file.read_bytes()).hexdigest()==mark["outputs"][file.name]
        with file.open(encoding="utf8",newline="") as fp:
            return list(csv.DictReader(fp))
    def square():
        return [[0.]*11 for _ in range(11)]
    fixed = [0.]*10
    seq = square()
    for r in read("stopping","states"):
        if r["case"]=="pilot_cap10":
            t,h = int(r["t"]),int(r["h"])
            seq[t][h] = float(r["stopping_continue_one" if t<10 else "stopping_continue_all"])
            if t==9:
                fixed[h] = float(r["fixed_k_continue_all"])
    def lottery(r):
        return r["case"]=="pilot" and int(r["max_k"])==10
    choose = [0.]*11
    for r in read("lottery","sizes"):
        if lottery(r):
            choose[int(r["k"])] = float(r["probability"])
    response = square()
    for r in read("lottery","states"):
        if lottery(r):
            response[int(r["k"])][int(r["h"])] = float(r["continue_all"])
    assert abs(sum(choose)-1)<1e-10
    labels = ["fixed9","random_cap10","sequential_cap10"]
    exact = [[None]*3 for _ in range(74)]
    for r in read("stopping","risks"):
        if r["case"]=="pilot_cap10":
            exact[int(r["x"])][0] = float(r["fixed_k_hits"])
            exact[int(r["x"])][2] = float(r["stopping_hits"])
    for r in read("lottery","risks"):
        if lottery(r):
            exact[int(r["x"])][1] = float(r["lottery_hits"])
    assert all(None not in row for row in exact)
    series = {}
    for r in read("streams","replicates"):
        key=(r["scenario"],int(r["delay"]),float(r["flip_p"]))
        table=series.setdefault(key,[])
        assert r["profile"]=="full" and int(r["replicate"])==len(table)
        names = [name[5:] for name in r if name.startswith("post_")]
        table.append([int(r["post_"+n])/32 for n in names])
    assert len(series)==20 and all(len(t)==512 for t in series.values())
    metrics = [(n,"historical") for n in names if n not in ("historical","shadow_11")]
    metrics += [("discounted_11",n) for n in ("discounted_no_probe","current_11","blind_11","shadow_11","random_probe","disagreement_probe","thompson_11","ucb_11","gated_11")]
    payload = dict(fixed=fixed,seq=seq,choose=choose,response=response,
                   series=list(series.values()),pairs=[(names.index(l),names.index(r)) for l,r in metrics])
    return payload,exact,labels,list(series),metrics


def compute(data,device,draws,resamples,seed):
    """CUDA kernels run on a single worker. Each trial samples a physical prefix."""
    import torch
    import time
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if device=="cuda":
        assert torch.cuda.is_available()
        hardware=torch.cuda.get_device_name(0)
    else:
        hardware="CPU test"
    dtype=torch.float64
    def to(x):
        return torch.tensor(x,dtype=dtype,device=device)
    def rand():
        return torch.rand((74,batch),dtype=dtype,device=device)
    fixed,seq,weights,response = [to(data[k]) for k in ("fixed","seq","choose","response")]
    x=torch.arange(74,dtype=dtype,device=device)[:,None]
    fallback=(350-x)/1267
    all_hits=x+(500-73)*fallback
    moments=torch.zeros((2,74,3),dtype=dtype,device=device)
    batch=min(draws,16384)
    assert draws%batch==0
    for block in range(draws//batch):
        # Lottery and fixed policies see the same first ten labels. Sequential
        # draws beyond a stopping event never influence the committed reward.
        k=torch.multinomial(weights,74*batch,True).reshape(74,batch)
        h=torch.zeros((74,batch),dtype=torch.long,device=device)
        alive=torch.ones_like(h,dtype=torch.bool)
        end=torch.zeros_like(h,dtype=dtype)
        lottery=torch.zeros_like(end)
        for t in range(11):
            stop=h+(500-t)*fallback
            go=rand()<seq[t,h]
            end=torch.where(alive & ~go,stop,end)
            alive=alive & go
            if t==10:
                end=torch.where(alive,all_hits,end)
            lottery=torch.where(k==t,torch.where(rand()<response[t,h],all_hits,stop),lottery)
            if t==9:
                deterministic=torch.where(rand()<fixed[h],all_hits,stop)
            if t<10:
                h=h+(rand()<(x-h)/(73-t)).long()
        ys=torch.stack([deterministic,lottery,end],dim=-1)
        moments[0]+=ys.sum(dim=1)
        moments[1]+=ys.square().sum(dim=1)
    mean=moments[0]/draws
    se=((moments[1]/draws-mean.square()).clamp(min=0)/(draws-1)).sqrt()
    # Paired resampling within each condition. A common replicate-index
    # matrix also keeps the four delay/noise settings of a schedule aligned.
    s=to(data["series"])
    ix,jx=zip(*data["pairs"])
    diff=s[:,:,list(ix)]-s[:,:,list(jx)]
    size=diff.shape[1]
    indices=torch.randint(0,size,(resamples,size),device=device)
    counts=torch.zeros_like(indices,dtype=dtype)
    counts.scatter_add_(1,indices,torch.ones_like(counts))
    b=counts@(diff.transpose(0,1).reshape(size,-1))/size
    q=torch.quantile(b,to([.025,.5,.975]),dim=0).reshape(3,diff.shape[0],-1)
    result=dict(mean=mean.tolist(),se=se.tolist(),quantiles=q.tolist(),
                delta=diff.mean(dim=1).tolist(),mcse=(diff.std(dim=1)/(size**.5)).tolist())
    result["meta"]=dict(device=hardware,torch=str(torch.__version__),cuda=torch.version.cuda,
        seed=seed,trials_per_state=draws,states=74,bootstrap_draws=resamples,
        seconds_in_compute=round(time.monotonic()-start,4))
    return result


def run(root,out,test=False,seed=202704):
    data,exact,labels,series,pairs=inputs(root)
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Use an empty GPU output folder")
    if test:
        result=compute(data,"cpu",2048,256,seed)
    else:
        import modal
        # No uploaded source directory, secrets, volumes, endpoints or deployment.
        app=modal.App("cao-synthetic-validation")
        image=modal.Image.debian_slim(python_version="3.13").pip_install("torch==2.7.1")
        worker=app.function(image=image,gpu="T4",timeout=240,max_containers=1,
                    scaledown_window=2,retries=0,serialized=True,include_source=False,
                    block_network=True)(compute)
        with modal.enable_output(),app.run():
            result=worker.remote(data,"cuda",131072,20000,seed)
    def save(name,rows):
        with (out/name).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    rows=[]
    for x,row in enumerate(exact):
        for j,policy in enumerate(labels):
            mu=result["mean"][x][j]
            se=result["se"][x][j]
            err=abs(mu-row[j])
            rows.append(dict(x=x,policy=policy,expected=row[j],simulated=mu,mcse=se,
                             absolute_error=err,within_7se=int(err<7*se+1e-6)))
    save("simulation.csv",rows)
    paired=[]
    for i,(scenario,delay,fp) in enumerate(series):
        for j,(left,right) in enumerate(pairs):
            low,med,high=[r[i][j] for r in result["quantiles"]]
            paired.append(dict(scenario=scenario,delay=delay,flip_p=fp,left=left,right=right,
                 mean=result["delta"][i][j],mcse=result["mcse"][i][j],
                 low=low,median=med,high=high))
    save("paired.csv",paired)
    metadata=result["meta"]
    metadata["policy_checks_passed"]=sum(r["within_7se"] for r in rows)
    metadata["maximum_absolute_error"]=max(r["absolute_error"] for r in rows)
    metadata["payload_sha256"]=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf8")
    print(metadata,flush=True)
    # Sample SD is unreliable for extremely rare events. Retain the original
    # diagnostic, but audit against an exact variance and bounded-variable check.
    from audit import check
    check(root,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--cpu-test",action="store_true")
    p.add_argument("--seed",type=int,default=202704)
    a=p.parse_args()
    run(a.results,a.out,a.cpu_test,a.seed)
