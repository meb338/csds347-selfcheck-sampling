import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import average_precision_score

SEED = 42
N_BOOT = 1000
TOLERANCE = 0.25

splits = json.loads(
    Path("data/processed/biography_splits.json").read_text()
)
cal_ids = sorted(splits["calibration"])
ds = load_from_disk("data/raw/wikibio_evaluation")
scores = pd.read_parquet("data/cache/nli_scores.parquet")
scores = scores[scores.bio_id.isin(cal_ids)].sort_values(
    ["bio_id", "sentence_id", "sample_id"]
)

severity_map = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}

groups = {
    (int(b), int(s)): g.contradiction_score.to_numpy()
    for (b, s), g in scores.groupby(["bio_id", "sentence_id"])
}

def adaptive(values):
    for n in range(3, 21):
        observed = values[:n]
        half_width = (
            1.96 * np.std(observed, ddof=1) / np.sqrt(n)
        )
        if half_width <= TOLERANCE or n == 20:
            return float(np.mean(observed)), n
    raise RuntimeError("No stopping point")

rows = []
for bio_id in cal_ids:
    for sid, annotation in enumerate(ds[bio_id]["annotation"]):
        values = groups[(bio_id, sid)]
        assert len(values) == 20
        adaptive_score, used = adaptive(values)
        rows.append({
            "bio_id": bio_id,
            "sentence_id": sid,
            "severity": severity_map[annotation],
            "nonfactual": int(annotation != "accurate"),
            "adaptive_score": adaptive_score,
            "adaptive_used": used,
            "fixed_3": float(np.mean(values[:3])),
            "fixed_5": float(np.mean(values[:5])),
            "fixed_20": float(np.mean(values[:20])),
        })

df = pd.DataFrame(rows)
by_bio = {
    b: g.copy()
    for b, g in df.groupby("bio_id")
}

def metrics(data, column):
    passages = data.groupby("boot_bio").agg(
        prediction=(column, "mean"),
        severity=("severity", "mean"),
    )

    return np.array([
        average_precision_score(
            data.nonfactual, data[column]
        ),
        spearmanr(
            passages.prediction, passages.severity
        ).statistic,
        pearsonr(
            passages.prediction, passages.severity
        ).statistic,
    ])

methods = ["fixed_3", "fixed_5", "fixed_20"]
rng = np.random.default_rng(SEED)

def sample_bios(ids):
    chunks = []
    for new_id, original_id in enumerate(ids):
        chunk = by_bio[int(original_id)].copy()
        chunk["boot_bio"] = new_id
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)

original = sample_bios(cal_ids)
point_adaptive = metrics(original, "adaptive_score")
point_fixed = {
    method: metrics(original, method)
    for method in methods
}

differences = {method: [] for method in methods}

for i in range(N_BOOT):
    sampled = rng.choice(
        cal_ids, size=len(cal_ids), replace=True
    )
    boot = sample_bios(sampled)
    adaptive_metrics = metrics(boot, "adaptive_score")

    for method in methods:
        fixed_metrics = metrics(boot, method)
        differences[method].append(
            adaptive_metrics - fixed_metrics
        )

    if (i + 1) % 200 == 0:
        print(f"Completed {i + 1}/{N_BOOT}", flush=True)

results = []
metric_names = ["auc_pr", "spearman", "pearson"]

for method in methods:
    diffs = np.array(differences[method])
    point_diff = point_adaptive - point_fixed[method]

    for j, metric in enumerate(metric_names):
        low, high = np.percentile(
            diffs[:, j], [2.5, 97.5]
        )

        results.append({
            "comparison": f"uncertainty_0.25 - {method}",
            "metric": metric,
            "difference": point_diff[j],
            "ci_lower": low,
            "ci_upper": high,
            "ci_excludes_zero": bool(
                low > 0 or high < 0
            ),
        })

result = pd.DataFrame(results)

out = Path("data/results/bootstrap_calibration.csv")
result.to_csv(out, index=False)

print("\n===== PAIRED BIOGRAPHY BOOTSTRAP =====")
print(result.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))
print("\nSaved:", out)
