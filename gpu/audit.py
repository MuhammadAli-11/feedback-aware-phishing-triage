"""Independently audit GPU output and the full CPU run. Only standard library required."""
from pathlib import Path
import argparse,csv,json,hashlib,math,statistics
from replicate import inputs


def read(f):
    with f.open(encoding="utf8",newline="") as fp:
        return list(csv.DictReader(fp))


def exact(data,x):
    """Yield variance using the actual without-replacement law, including rare stops."""
    c=(350-x)/1267
    take=x+(500-73)*c
    def distribution(weights,action):
        for k,prob in enumerate(weights):
            if prob:
                for h in range(k+1):
                    mass=prob*math.comb(x,h)*math.comb(73-x,k-h)/math.comb(73,k)
                    buy=action[k][h]
                    yield mass*buy,take
                    yield mass*(1-buy),h+(500-k)*c
    def sequential():
        mass=[1.]
        for t in range(11):
            nxt=[0.]*(t+2)
            for h,q in enumerate(mass):
                if not q:
                    continue
                go=data["seq"][t][h]
                yield q*(1-go),h+(500-t)*c
                if t==10:
                    yield q*go,take
                else:
                    p=(x-h)/(73-t)
                    nxt[h]+=q*go*(1-p)
                    nxt[h+1]+=q*go*p
            mass=nxt
    def summarize(items):
        a=list(items)
        assert abs(sum(w for w,y in a)-1)<1e-9 and min(w for w,y in a)>-1e-12
        mean=math.fsum(w*y for w,y in a)
        var=math.fsum(w*(y-mean)**2 for w,y in a)
        return mean, max(0.,var)
    return [summarize(distribution([0.]*9+[1.],[None]*9+[data["fixed"]])),
            summarize(distribution(data["choose"],data["response"])), summarize(sequential())]


def check(root,gpu):
    files=0
    for stage in ("moment","four","lottery","stopping","streams","replay","scores"):
        where=root/stage
        for name,d in json.loads((where/"done.json").read_text())["outputs"].items():
            assert hashlib.sha256((where/name).read_bytes()).hexdigest()==d
            files+=1
    data,expected,policies,series,pairs=inputs(root)
    meta=json.loads((gpu/"metadata.json").read_text())
    assert meta["payload_sha256"]==hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    batches=meta["trials_per_state"]
    stats=read(gpu/"simulation.csv")
    assert len(stats)==222
    log=math.log(2*222/.01)
    residual=0
    for x in range(74):
        for j,(mean,var) in enumerate(exact(data,x)):
            row=stats[3*x+j]
            assert int(row["x"])==x and row["policy"]==policies[j]
            residual=max(residual,abs(mean-expected[x][j]))
            err=abs(float(row["simulated"])-mean)
            # Conservative range 83 for gains of stop or commit over 500*c.
            # Stop lies in [-10c,10(1-c)], commit in [-73c,73(1-c)].
            se=math.sqrt(var/batches)
            bound=math.sqrt(2*log)*se+2*83*log/(3*batches)
            row.update(exact_se=se,simultaneous_bound=bound,inside_bound=int(err<=bound+1e-7))
    assert residual<1e-8
    with (gpu/"exact_validation.csv").open("w",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(stats[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(stats)
    bootstrap=read(gpu/"paired.csv")
    assert len(bootstrap)==len(series)*len(pairs)
    for i,key in enumerate(series):
        for j,(left,right) in enumerate(pairs):
            row=bootstrap[i*len(pairs)+j]
            assert (row["scenario"],int(row["delay"]),float(row["flip_p"]))==key
            assert (left,right)==(row["left"],row["right"])
            assert float(row["low"])<=float(row["median"])<=float(row["high"])
            a,b=data["pairs"][j]
            vals=[v[a]-v[b] for v in data["series"][i]]
            assert abs(statistics.mean(vals)-float(row["mean"]))<1e-9
            assert abs(statistics.stdev(vals)/math.sqrt(len(vals))-float(row["mcse"]))<1e-9
    reviews=read(root/"scores/score_effects.csv")
    assert len(reviews)==322
    for r in reviews+read(root/"replay/replay_splits.csv"):
        assert abs(float(r["vs_frozen"])-float(r["forced"])-float(r["rerank"])+float(r["depletion"]))<1e-7
        if float(r["timely"])==0:
            assert abs(float(r["vs_blind"]))<1e-8
    for row in read(root/"streams/streams_queues.csv"):
        assert abs(sum(float(row["mean_"+k]) for k in ("11","10","01","00"))-500)<1e-8
    delays=[r for r in bootstrap if r["right"]=="shadow_11" and int(r["delay"])>0]
    assert len(delays)==10 and all(abs(float(r["mean"]))<1e-10 for r in delays)
    report=dict(full_csv_hashes_checked=files,gpu_rows=len(stats),
        within_seven_sample_mcse=sum(int(r["within_7se"]) for r in stats),
        simultaneous_checks_passed=sum(r["inside_bound"] for r in stats),
        largest_exact_difference=residual,paired_comparisons=len(bootstrap),
        score_scenarios=len(reviews),delayed_null_checks=len(delays))
    (gpu/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
    assert report["simultaneous_checks_passed"]==222


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("gpu",type=Path)
    args=parser.parse_args()
    check(args.root,args.gpu)
