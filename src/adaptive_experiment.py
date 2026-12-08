import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

SCORES = "data/cache/nli_scores.parquet"
DATASET = "data/raw/wikibio_evaluation"
SPLITS = "data/processed/biography_splits.json"

MIN_SAMPLES = 3
MAX_SAMPLES = 20
PATIENCE = 2

THRESHOLDS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10]

severity_map = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}

def adaptive_stop(values, threshold):
    running_sum = 0.0
    previous_mean = None
    stable_count = 0

    for i, value in enumerate(values):
        running_sum += value
        current_mean = running_sum / (i + 1)

        if previous_mean is not None and i + 1 >= MIN_SAMPLES:
            change = abs(current_mean - previous_mean)

            if change <= threshold:
                stable_count += 1
            else:
                stable_count = 0

            if stable_count >= PATIENCE:
                return current_mean, i + 1

        previous_mean = current_mean

    return running_sum / len(values), len(values)


def evaluate(rows):
    auc_pr = average_precision_score(
        rows["nonfactual"], rows["nli_score"]
    )
    auroc = roc_auc_score(
        rows["nonfactual"], rows["nli_score"]
    )

    passages = rows.groupby("bio_id").agg(
        predicted=("nli_score", "mean"),
        severity=("severity", "mean"),
    )

    rho = spearmanr(
        passages["severity"], passages["predicted"]
    ).statistic

    return auc_pr, auroc, rho


def main():
    ds = load_from_disk(DATASET)
    scores = pd.read_parquet(SCORES)
    splits = json.loads(Path(SPLITS).read_text())

    labels = []
    for bio_id, row in enumerate(ds):
        for sentence_id, annotation in enumerate(row["annotation"]):
            labels.append({
                "bio_id": bio_id,
                "sentence_id": sentence_id,
                "nonfactual": int(annotation != "accurate"),
                "severity": severity_map[annotation],
            })

    labels = pd.DataFrame(labels)

    scores = scores.sort_values(
        ["bio_id", "sentence_id", "sample_id"]
    )

    groups = {
        (int(b), int(s)): g["contradiction_score"].to_numpy()
        for (b, s), g in scores.groupby(["bio_id", "sentence_id"])
    }

    output = []

    for threshold in THRESHOLDS:
        predictions = []

        for row in labels.itertuples(index=False):
            values = groups[(row.bio_id, row.sentence_id)]
            score, used = adaptive_stop(values, threshold)

            predictions.append({
                "bio_id": row.bio_id,
                "sentence_id": row.sentence_id,
                "nonfactual": row.nonfactual,
                "severity": row.severity,
                "nli_score": score,
                "samples_used": used,
            })

        predictions = pd.DataFrame(predictions)

        for split_name, bio_ids in splits.items():
            subset = predictions[
                predictions["bio_id"].isin(bio_ids)
            ].copy()

            auc_pr, auroc, rho = evaluate(subset)

            avg_samples = subset["samples_used"].mean()
            savings = 100 * (1 - avg_samples / MAX_SAMPLES)

            output.append({
                "split": split_name,
                "threshold": threshold,
                "auc_pr": auc_pr,
                "auroc": auroc,
                "spearman": rho,
                "avg_samples": avg_samples,
                "nli_savings_pct": savings,
            })

    results = pd.DataFrame(output)

    outpath = Path("data/results/adaptive_threshold_sweep.csv")
    results.to_csv(outpath, index=False)

    print("\n===== CALIBRATION RESULTS =====")
    calibration = results[results["split"] == "calibration"]
    print(calibration.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    ))

    print("\nSaved:", outpath)
    print(
        "\nNote: Test results are exploratory until a "
        "threshold is selected without using the test split."
    )


if __name__ == "__main__":
    main()
