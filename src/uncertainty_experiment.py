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
TOLERANCES = [0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25]

severity_map = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}

def uncertainty_stop(values, tolerance):
    for n in range(MIN_SAMPLES, MAX_SAMPLES + 1):
        observed = values[:n]
        mean = np.mean(observed)

        std = np.std(observed, ddof=1)
        half_width = 1.96 * std / np.sqrt(n)

        if half_width <= tolerance or n == MAX_SAMPLES:
            return float(mean), n

    raise RuntimeError("Stopping rule failed.")


def evaluate(rows):
    auc = average_precision_score(
        rows["nonfactual"], rows["nli_score"]
    )

    auroc = roc_auc_score(
        rows["nonfactual"], rows["nli_score"]
    )

    passages = rows.groupby("bio_id").agg(
        prediction=("nli_score", "mean"),
        severity=("severity", "mean"),
    )

    rho = spearmanr(
        passages["prediction"],
        passages["severity"]
    ).statistic

    return auc, auroc, rho


def main():
    ds = load_from_disk(DATASET)
    scores = pd.read_parquet(SCORES)

    splits = json.loads(Path(SPLITS).read_text())
    cal_ids = set(splits["calibration"])

    scores = scores[
        scores["bio_id"].isin(cal_ids)
    ].sort_values(
        ["bio_id", "sentence_id", "sample_id"]
    )

    groups = {
        (int(b), int(s)): g["contradiction_score"].to_numpy()
        for (b, s), g in scores.groupby(["bio_id", "sentence_id"])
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

    for tolerance in TOLERANCES:
        predictions = []

        for row in labels.itertuples(index=False):
            values = groups[(row.bio_id, row.sentence_id)]
            score, used = uncertainty_stop(values, tolerance)

            predictions.append({
                "bio_id": row.bio_id,
                "sentence_id": row.sentence_id,
                "nonfactual": row.nonfactual,
                "severity": row.severity,
                "nli_score": score,
                "samples_used": used,
            })

        predictions = pd.DataFrame(predictions)

        auc, auroc, rho = evaluate(predictions)
        avg_samples = predictions["samples_used"].mean()

        results.append({
            "method": f"uncertainty_{tolerance:g}",
            "tolerance": tolerance,
            "auc_pr": auc,
            "auroc": auroc,
            "spearman": rho,
            "avg_samples": avg_samples,
            "nli_savings_pct": 100 * (1 - avg_samples / 20),
        })

    result = pd.DataFrame(results)

    out = Path("data/results/uncertainty_calibration.csv")
    result.to_csv(out, index=False)

    print("\n===== UNCERTAINTY-BASED ADAPTIVE STOPPING =====")
    print(result.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ))

    print("\nSaved:", out)


if __name__ == "__main__":
    main()
