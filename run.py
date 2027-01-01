"""Reproducible, offline experiments. Full runs can resume at stage boundaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import scipy
import four, moment, replay, scores, stopping, streams, lottery

ROOT = Path(__file__).resolve().parent
STAGES = ("moment","stopping","lottery","four","replay","scores","streams")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    if not __debug__:
        raise RuntimeError("Run without -O for the verification checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=["smoke","full"],default="smoke")
    p.add_argument("--stage",choices=[*STAGES,"all","synthetic"],default="all")
    p.add_argument("--seed",type=int,default=2027)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--fresh",type=Path,help="Local CSV. Requires --stage scores")
    a = p.parse_args()
    if a.seed<0 or (a.fresh and a.stage!="scores"):
        p.error("Check the seed or fresh file stage")
    steps = list(STAGES) if a.stage=="all" else [a.stage]
    if a.stage=="synthetic":
        steps = ["moment","stopping","lottery","streams"]
    sources = sorted(ROOT.glob("*.py"))+[ROOT/"requirements.txt"]
    if set(steps)&{"replay","four"}:
        sources.append(ROOT/"data/counts.npz")
    if "scores" in steps and not a.fresh:
        sources.append(ROOT/"data/scores.npz")
    cfg = dict(profile=a.profile,stages=steps,seed=a.seed,python=platform.python_version(),
        numpy=np.__version__,scipy=scipy.__version__,fresh_sha256=digest(a.fresh) if a.fresh else None,
        inputs={f.relative_to(ROOT).as_posix():digest(f) for f in sources})
    a.out.mkdir(parents=True,exist_ok=True)
    manifest = a.out/"config.json"
    if any(a.out.iterdir()):
        if not a.resume or not manifest.is_file() or json.loads(manifest.read_text())!=cfg:
            p.error("Choose an empty output directory or use --resume on a matching run")
    else:
        manifest.write_text(json.dumps(cfg,indent=2)+"\n",encoding="utf8")
    full = a.profile=="full"
    for s in steps:
        d = a.out/s
        d.mkdir(exist_ok=True)
        check = d/"done.json"
        if check.is_file():
            record = json.loads(check.read_text())
            if any(digest(d/key)!=val for key,val in record["outputs"].items()):
                raise ValueError("Modified results in "+s)
            print("Verified",s,flush=True)
            continue
        before = time.monotonic()
        print("Running",s,flush=True)
        if s in ("lottery","stopping"):
            globals()[s].run(d)
        elif s=="scores":
            scores.run(d,full,a.seed,a.fresh)
        else:
            globals()[s].run(d,full,a.seed)
        hashes = {f.name:digest(f) for f in sorted(d.glob("*.csv"))}
        assert hashes
        tmp = d/"done.part"
        tmp.write_text(json.dumps(dict(outputs=hashes,seconds=round(time.monotonic()-before,3)),
                                  indent=2)+"\n",encoding="utf8")
        tmp.replace(check)
    print("Completed",a.profile,a.out)


if __name__=="__main__":
    run()
