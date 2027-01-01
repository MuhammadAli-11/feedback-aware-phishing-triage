"""Validate published paired predictions and return per-seed counts."""
import json
import numpy as np

MODES = ("basic", "full")
DATASETS = {"original": 1, "rephrased": 6}
LABELS = ("phishing", "spam", "valid")


def load_predictions(path):
    """Index by run, mode, dataset and email ID, checking uniqueness."""
    records = {}
    models = set()
    with path.open(encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            d = json.loads(line)
            models.add(d["model"])
            mode, dataset = d["prompt_type"], d["dataset"]
            seed, email = d["original_seed_id"], d["email_id"]
            key = (d["run"], mode, dataset, email)
            label, pred = d["ground_truth"].casefold(), d["prediction"].casefold()
            if (key in records or d["run"] != 1 or mode not in MODES
                    or dataset not in DATASETS or not isinstance(seed, int)
                    or not isinstance(email, int) or label not in LABELS or pred not in LABELS):
                raise ValueError(f"Invalid or duplicate observation: {path.name} line {line_no}")
            records[key] = (seed, label, pred == "phishing")
    if not records or len(models) != 1:
        raise ValueError("Expected one model per nonempty input")
    return records, models.pop()


def paired_counts(directory):
    left, gemini = load_predictions(directory / "results_raw_gemini.jsonl")
    right, qwen = load_predictions(directory / "results_raw_qwen.jsonl")
    if "gemini" not in gemini.lower() or "qwen" not in qwen.lower():
        raise ValueError("Unexpected models")
    if left.keys() != right.keys():
        raise ValueError("Incomplete model pairing")
    labels, items = {}, {mode: {} for mode in MODES}
    for key, (seed, label, _) in left.items():
        _, mode, dataset, email = key
        if right[key][:2] != (seed, label) or labels.setdefault(seed, label) != label:
            raise ValueError("Seed or ground truth mismatch")
        items[mode][dataset, email] = seed
    if items["basic"] != items["full"]:
        raise ValueError("Prompt modes must cover identical items and seeds")
    index = {s: i for i, s in enumerate(sorted(labels))}
    # Per-seed sufficient statistics. Columns 0:4 count all items, 4:8 positives.
    arrays = {(m, d): np.zeros((len(index), 8), dtype=np.int64)
              for m in MODES for d in DATASETS}
    for key, (seed, label, a) in left.items():
        _, mode, dataset, _ = key
        j = 3 - 2 * int(a) - int(right[key][2])
        row = arrays[mode, dataset][index[seed]]
        row[j] += 1
        row[4 + j] += int(label == "phishing")
    for (_, dataset), table in arrays.items():
        if not np.all(table[:, :4].sum(axis=1) == DATASETS[dataset]):
            raise ValueError("Expected one original and six variants per seed and prompt")
    audit = dict(gemini_model=gemini, qwen_model=qwen, rows_per_model=len(left),
                 matched_pairs=len(left), seeds=len(index),
                 **{f"{c}_seeds": sum(v == c for v in labels.values()) for c in LABELS})
    return arrays, audit


