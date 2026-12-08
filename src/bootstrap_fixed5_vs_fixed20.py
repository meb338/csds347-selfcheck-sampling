import numpy as np
import pandas as pd
from pathlib import Path
from datasets import load_from_disk
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import spearmanr, pearsonr

N_BOOT = 2000
SEED = 44720
OUT = Path("data/results")
OUT.mkdir(parents=True, exist_ok=True)

ds = load_from_disk("data/raw/wikibio_evaluation")
cache = pd.read_parquet("data/cache/nli_scores.parquet")
cache = cache.sort_values(["bio_id", "sentence_id", "sample_id"])

SEVERITY = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}

bio_ids = sorted(cache.bio_id.unique())
n_bios = len(bio_ids)

# Store complete sentence records within each biography.
biographies = []

for bio_id in bio_ids:
    bio_scores = cache[cache.bio_id == bio_id]
    annotations = ds[int(bio_id)]["annotation"]

    fixed5 = []
    fixed20 = []
    labels = []
    severities = []

    for sid, annotation in enumerate(annotations):
        values = bio_scores[
            bio_scores.sentence_id == sid
        ]["contradiction_score"].to_numpy()

        assert len(values) == 20, (bio_id, sid, len(values))
        assert annotation in SEVERITY, annotation

        fixed5.append(values[:5].mean())
        fixed20.append(values.mean())
        labels.append(int(annotation != "accurate"))
        severities.append(SEVERITY[annotation])

    biographies.append({
        "fixed5": np.asarray(fixed5),
        "fixed20": np.asarray(fixed20),
        "labels": np.asarray(labels),
        "human": float(np.mean(severities)),
    })

assert n_bios == 238
print(f"Loaded {n_bios} biographies", flush=True)


def evaluate(sample_indices):
    labels = np.concatenate([
        biographies[i]["labels"] for i in sample_indices
    ])

    human = np.asarray([
        biographies[i]["human"] for i in sample_indices
    ])

    result = {}

    for method in ["fixed5", "fixed20"]:
        scores = np.concatenate([
            biographies[i][method] for i in sample_indices
        ])

        passage_scores = np.asarray([
            biographies[i][method].mean()
            for i in sample_indices
        ])

        result[method] = {
            "auc_pr": average_precision_score(labels, scores),
            "auroc": roc_auc_score(labels, scores),
            "spearman": spearmanr(
                human, passage_scores
            ).statistic,
            "pearson": pearsonr(
                human, passage_scores
            ).statistic,
        }

    return result


metrics = ["auc_pr", "auroc", "spearman", "pearson"]
original = evaluate(np.arange(n_bios))

print("\nORIGINAL FULL-DATASET DIFFERENCES")
for metric in metrics:
    diff = original["fixed5"][metric] - original["fixed20"][metric]
    print(
        f"{metric}: fixed5={original['fixed5'][metric]:.4f}, "
        f"fixed20={original['fixed20'][metric]:.4f}, "
        f"difference={diff:+.4f}"
    )

rng = np.random.default_rng(SEED)
rows = []

for b in range(N_BOOT):
    sampled = rng.integers(0, n_bios, size=n_bios)

    # Rare degenerate replicates may lack sufficient variation.
    result = evaluate(sampled)

    row = {"replicate": b + 1}
    for metric in metrics:
        row[f"fixed5_{metric}"] = result["fixed5"][metric]
        row[f"fixed20_{metric}"] = result["fixed20"][metric]
        row[f"diff_{metric}"] = (
            result["fixed5"][metric]
            - result["fixed20"][metric]
        )

    rows.append(row)

    if (b + 1) % 250 == 0:
        print(f"Completed {b + 1}/{N_BOOT}", flush=True)

runs = pd.DataFrame(rows)
runs.to_csv(
    OUT / "fixed5_vs_fixed20_bootstrap_replicates.csv",
    index=False
)

summary = []

for metric in metrics:
    values = runs[f"diff_{metric}"].dropna()
    point = (
        original["fixed5"][metric]
        - original["fixed20"][metric]
    )

    lo, hi = np.quantile(values, [0.025, 0.975])

    summary.append({
        "metric": metric,
        "fixed5": original["fixed5"][metric],
        "fixed20": original["fixed20"][metric],
        "difference": point,
        "ci_lower": lo,
        "ci_upper": hi,
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "valid_replicates": len(values),
    })

summary = pd.DataFrame(summary)
summary.to_csv(
    OUT / "fixed5_vs_fixed20_bootstrap_summary.csv",
    index=False
)

print("\n===== PAIRED BIOGRAPHY BOOTSTRAP =====")
print(
    summary.to_string(
        index=False, float_format=lambda x: f"{x:.5f}"
    )
)

print("\nSaved results to", OUT, flush=True)
