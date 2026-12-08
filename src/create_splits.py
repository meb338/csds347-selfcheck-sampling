import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk

ds = load_from_disk("data/raw/wikibio_evaluation")

rng = np.random.default_rng(42)
ids = rng.permutation(len(ds))

n_dev = round(len(ids) * 0.20)
n_cal = round(len(ids) * 0.40)

splits = {
    "development": sorted(ids[:n_dev].tolist()),
    "calibration": sorted(ids[n_dev:n_dev+n_cal].tolist()),
    "test": sorted(ids[n_dev+n_cal:].tolist()),
}

assert sum(len(v) for v in splits.values()) == len(ds)
assert len(set(sum(splits.values(), []))) == len(ds)

path = Path("data/processed/biography_splits.json")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(splits, indent=2))

for name, values in splits.items():
    print(f"{name}: {len(values)} biographies")

print("Saved:", path)
