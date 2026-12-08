import json
from pathlib import Path

import pandas as pd
from datasets import load_from_disk
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ds = load_from_disk("data/raw/wikibio_evaluation")
scores = pd.read_parquet("data/cache/nli_scores.parquet")
splits = json.loads(
    Path("data/processed/biography_splits.json").read_text()
)

cal_ids = set(splits["calibration"])
scores = scores[scores["bio_id"].isin(cal_ids)].copy()

severity_map = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}

labels = []
for bio_id in sorted(cal_ids):
    for sentence_id, annotation in enumerate(ds[bio_id]["annotation"]):
        labels.append({
            "bio_id": bio_id,
            "sentence_id": sentence_id,
            "nonfactual": int(annotation != "accurate"),
            "severity": severity_map[annotation],
        })

labels = pd.DataFrame(labels)

results = []

for k in range(1, 21):
    subset = scores[scores["sample_id"] < k]

    means = (
        subset.groupby(["bio_id", "sentence_id"], as_index=False)
        ["contradiction_score"].mean()
        .rename(columns={"contradiction_score": "nli_score"})
    )

    evaluated = labels.merge(
        means,
        on=["bio_id", "sentence_id"],
        validate="one_to_one"
    )

    auc = average_precision_score(
        evaluated["nonfactual"],
        evaluated["nli_score"]
    )

    auroc = roc_auc_score(
        evaluated["nonfactual"],
        evaluated["nli_score"]
    )

    passage = evaluated.groupby("bio_id").agg(
        prediction=("nli_score", "mean"),
        severity=("severity", "mean")
    )

    rho = spearmanr(
        passage["prediction"],
        passage["severity"]
    ).statistic

    results.append({
        "method": f"fixed_{k}",
        "avg_samples": float(k),
        "auc_pr": auc,
        "auroc": auroc,
        "spearman": rho,
        "nli_savings_pct": 100 * (1 - k / 20),
    })

fixed = pd.DataFrame(results)

adaptive = pd.read_csv(
    "data/results/adaptive_threshold_sweep.csv"
)
adaptive = adaptive[adaptive["split"] == "calibration"].copy()
adaptive["method"] = adaptive["threshold"].map(
    lambda t: f"adaptive_{t:g}"
)

combined = pd.concat([
    fixed,
    adaptive[[
        "method", "avg_samples", "auc_pr",
        "auroc", "spearman", "nli_savings_pct"
    ]]
], ignore_index=True)

combined = combined.sort_values("avg_samples")

out = Path("data/results/calibration_comparison.csv")
combined.to_csv(out, index=False)

print("\n===== CALIBRATION COMPARISON =====")
print(combined[[
    "method", "avg_samples", "auc_pr",
    "spearman", "nli_savings_pct"
]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nSaved:", out)
