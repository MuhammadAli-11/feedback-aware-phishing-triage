"""Rebuild the paired flag table from verified upstream classification files."""
from pathlib import Path
import csv
import hashlib
import sys
import numpy as np
from paired_llm import paired_counts


def build(directory, destination):
    for row in csv.DictReader((Path(__file__).parent/"data/llm_sources.csv").open(encoding="utf8")):
        p = directory/row["filename"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=row["sha256"]:
            raise ValueError("Unrecognized input "+p.name)
    records,meta = paired_counts(directory)
    order = np.random.default_rng(104729).permutation(meta["seeds"])
    arrays = {"_".join(k):v[order].astype(np.uint8) for k,v in records.items()}
    destination.mkdir(exist_ok=True,parents=True)
    path = destination/"counts.npz"
    if path.exists():
        with np.load(path,allow_pickle=False) as frozen:
            if set(frozen.files)!=set(arrays) or not all(np.array_equal(frozen[k],v) for k,v in arrays.items()):
                raise ValueError("Existing counts disagree")
        print("Verified all four paired tables.")
    else:
        np.savez_compressed(path,**arrays)
        print("Created",path)


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("Usage: python make_counts.py DIR_WITH_JSONL_FILES")
    build(Path(sys.argv[1]),Path(__file__).parent/"data")
