from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

DATASET = "data/raw/wikibio_evaluation"
SCORES = "data/cache/nli_scores.parquet"
OUTPUT = Path("data/results")

OUTPUT.mkdir(parents=True, exist_ok=True)

print("Loading dataset and cached scores...")

ds = load_from_disk(DATASET)
scores = pd.read_parquet(SCORES)

# Validate score coverage before evaluating.
assert len(scores) == 38160
assert not scores.duplicated(
    ["bio_id", "sentence_id", "sample_id"]
).any()

counts = scores.groupby(["bio_id", "sentence_id"]).size()
assert len(counts) == 1908
assert (counts == 20).all()

# Average contradiction probability over all 20 samples.
sentence_scores = (
    scores.groupby(["bio_id", "sentence_id"], as_index=False)
    ["contradiction_score"]
    .mean()
    .rename(columns={"contradiction_score": "nli_score"})
)

label_rows = []

severity_map = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}

for bio_id, row in enumerate(ds):
    for sentence_id, annotation in enumerate(row["annotation"]):
        if annotation not in severity_map:
            raise ValueError(f"Unknown annotation: {annotation}")

        label_rows.append({
            "bio_id": bio_id,
            "sentence_id": sentence_id,
            "annotation": annotation,
            "severity": severity_map[annotation],
            "nonfactual": int(annotation != "accurate"),
        })

labels = pd.DataFrame(label_rows)

evaluated = labels.merge(
    sentence_scores,
    on=["bio_id", "sentence_id"],
    how="inner",
    validate="one_to_one",
)

assert len(evaluated) == 1908

# Sentence-level binary classification metrics.
auc_pr = average_precision_score(
    evaluated["nonfactual"],
    evaluated["nli_score"],
)

auroc = roc_auc_score(
    evaluated["nonfactual"],
    evaluated["nli_score"],
)

# Passage-level scores: mean across sentences.
passages = (
    evaluated.groupby("bio_id", as_index=False)
    .agg(
        predicted_score=("nli_score", "mean"),
        human_severity=("severity", "mean"),
        sentence_count=("sentence_id", "count"),
    )
)

spearman = spearmanr(
    passages["human_severity"],
    passages["predicted_score"],
)

print("\n===== SELFCHECKGPT-NLI BASELINE =====")
print("Biographies:", len(passages))
print("Annotated sentences:", len(evaluated))
print("Samples per sentence: 20")

print("\nSentence-level metrics:")
print(f"AUC-PR: {auc_pr:.4f}")
print(f"AUROC: {auroc:.4f}")

print("\nPassage-level metrics:")
print(f"Spearman rho: {spearman.statistic:.4f}")
print(f"Spearman p-value: {spearman.pvalue:.4g}")

print("\nAverage NLI score by annotation:")
print(
    evaluated.groupby("annotation")["nli_score"]
    .agg(["count", "mean", "median"])
    .round(4)
)

evaluated.to_csv(
    OUTPUT / "baseline_sentence_scores.csv",
    index=False,
)

passages.to_csv(
    OUTPUT / "baseline_passage_scores.csv",
    index=False,
)

print("\nResults saved to:", OUTPUT)
