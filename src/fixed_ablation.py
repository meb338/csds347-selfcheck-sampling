from pathlib import Path

import pandas as pd
from datasets import load_from_disk
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

DATASET = "data/raw/wikibio_evaluation"
SCORES = "data/cache/nli_scores.parquet"
OUTPUT = Path("data/results/fixed_ablation.csv")

BUDGETS = [1, 2, 3, 5, 10, 15, 20]

severity_map = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}

print("Loading dataset...")
ds = load_from_disk(DATASET)
scores = pd.read_parquet(SCORES)

# Build human annotation table.
labels = []

for bio_id, row in enumerate(ds):
    for sentence_id, annotation in enumerate(row["annotation"]):
        labels.append({
            "bio_id": bio_id,
            "sentence_id": sentence_id,
            "annotation": annotation,
            "nonfactual": int(annotation != "accurate"),
            "severity": severity_map[annotation],
        })

labels = pd.DataFrame(labels)

# Validate that each sentence has exactly 20 distinct samples.
keys = ["bio_id", "sentence_id", "sample_id"]
assert not scores.duplicated(keys).any()

counts = scores.groupby(["bio_id", "sentence_id"])["sample_id"].nunique()
assert len(counts) == len(labels)
assert (counts == 20).all()
assert scores["sample_id"].between(0, 19).all()

results = []

for k in BUDGETS:
    subset = scores[scores["sample_id"] < k]

    sentence_scores = (
        subset.groupby(["bio_id", "sentence_id"], as_index=False)
        ["contradiction_score"]
        .mean()
        .rename(columns={"contradiction_score": "nli_score"})
    )

    evaluated = labels.merge(
        sentence_scores,
        on=["bio_id", "sentence_id"],
        validate="one_to_one",
    )

    assert len(evaluated) == len(labels)

    auc_pr = average_precision_score(
        evaluated["nonfactual"],
        evaluated["nli_score"],
    )

    auroc = roc_auc_score(
        evaluated["nonfactual"],
        evaluated["nli_score"],
    )

    passages = (
        evaluated.groupby("bio_id", as_index=False)
        .agg(
            predicted_score=("nli_score", "mean"),
            human_severity=("severity", "mean"),
        )
    )

    rho = spearmanr(
        passages["human_severity"],
        passages["predicted_score"],
    ).statistic

    results.append({
        "samples": k,
        "sentence_auc_pr": auc_pr,
        "sentence_auroc": auroc,
        "passage_spearman": rho,
        "sample_savings_pct": 100 * (1 - k / 20),
    })

result_df = pd.DataFrame(results)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result_df.to_csv(OUTPUT, index=False)

print("\n===== FIXED-SAMPLE ABLATION =====")
print(result_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}",
))

print("\nSaved:", OUTPUT)
