"""Convert existing local numeric predictions into anonymous replay arrays."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def package(folder, dest):
    rows = {}
    receipts = {}
    for name in ("predictions.csv", "external_predictions.csv"):
        path = folder / name
        receipts[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        seen = set()
        with path.open(newline="", encoding="utf8") as fp:
            for row in csv.DictReader(fp):
                source = row.get("source") or row["set"]
                train, part = row["train"], row["part"]
                tag = (train, row["set"], row["id"])
                if tag in seen or train not in ("Gen", "Seed"):
                    raise ValueError("Duplicated IDs or unexpected training data")
                seen.add(tag)
                if part == "cal":
                    assert source == train
                    source = "cal"
                else:
                    assert part in ("test", "external")
                rows.setdefault(train+"_"+source, []).append(
                    (int(row["cluster"]), int(row["y"]), float(row["word"]), float(row["char"])))
    sizes = dict(Seed=629, Gen=2301, Val=2000, trec5=32225, trec6=11477, trec7=25194)
    arrays = {key: np.asarray(x, dtype="<f8") for key,x in rows.items()}
    for t in ("Gen", "Seed"):
        for s, size in dict(sizes, cal=665 if t=="Seed" else 2301).items():
            a = arrays[t+"_"+s]
            assert len(a)==size and np.isfinite(a).all()
            assert np.isin(a[:,1], (0,1)).all() and ((a[:,2:]>=0)&(a[:,2:]<=1)).all()
            if s in ("Seed","Gen","Val"):
                assert not np.intersect1d(a[:,0], arrays[t+"_cal"][:,0]).size
    assert len(arrays)==14
    dest.mkdir(exist_ok=True,parents=True)
    if any((dest/f).exists() for f in ("scores.npz", "score_inputs.json")):
        raise FileExistsError("Use a new destination for the converted scores")
    np.savez_compressed(dest/"scores.npz", **dict(sorted(arrays.items())))
    (dest/"score_inputs.json").write_text(json.dumps(receipts,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    package(a.folder, a.dest)
