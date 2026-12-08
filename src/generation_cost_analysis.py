import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

SCORES = "data/cache/nli_scores.parquet"
DATASET = "data/raw/wikibio_evaluation"
SPLITS = "data/processed/biography_splits.json"
OUTPUT = Path("data/results")

MIN_SAMPLES = 3
MAX_SAMPLES = 20

SEVERITY = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}


def uncertainty_stop(values, tolerance):
    for n in range(MIN_SAMPLES, MAX_SAMPLES + 1):
        observed = values[:n]
        mean = float(np.mean(observed))

        std = np.std(observed, ddof=1)
        half_width = 1.96 * std / np.sqrt(n)

        if half_width <= tolerance or n == MAX_SAMPLES:
            return mean, n

    raise RuntimeError("Stopping rule failed")


def evaluate(predictions, method):
    auc_pr = average_precision_score(
        predictions["nonfactual"],
        predictions["nli_score"],
    )

    auroc = roc_auc_score(
        predictions["nonfactual"],
        predictions["nli_score"],
    )

    passages = predictions.groupby("bio_id").agg(
        prediction=("nli_score", "mean"),
        severity=("severity", "mean"),
        max_samples=("samples_used", "max"),
        sentence_count=("sentence_id", "count"),
    )

    spearman = spearmanr(
        passages["prediction"],
        passages["severity"],
    ).statistic

    pearson = pearsonr(
        passages["prediction"],
        passages["severity"],
    ).statistic

    avg_nli = predictions["samples_used"].mean()
    avg_generated = passages["max_samples"].mean()

    return {
        "method": method,
        "auc_pr": auc_pr,
        "auroc": auroc,
        "spearman": spearman,
        "pearson": pearson,
        "avg_nli_per_sentence": avg_nli,
        "nli_savings_pct": 100 * (1 - avg_nli / 20),
        "avg_generated_per_bio": avg_generated,
        "generation_savings_pct": 100 * (
            1 - avg_generated / 20
        ),
        "bios_requiring_all_20_pct": 100 * (
            passages["max_samples"] == 20
        ).mean(),
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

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
        for (b, s), g in scores.groupby(
            ["bio_id", "sentence_id"]
        )
    }

    labels = []

    for bio_id in sorted(cal_ids):
        for sentence_id, annotation in enumerate(
            ds[bio_id]["annotation"]
        ):
            labels.append({
                "bio_id": bio_id,
                "sentence_id": sentence_id,
                "nonfactual": int(
                    annotation != "accurate"
                ),
                "severity": SEVERITY[annotation],
            })

    labels = pd.DataFrame(labels)

    methods = [
        ("fixed_3", "fixed", 3),
        ("fixed_4", "fixed", 4),
        ("fixed_5", "fixed", 5),
        ("fixed_6", "fixed", 6),
        ("fixed_8", "fixed", 8),
        ("fixed_9", "fixed", 9),
        ("fixed_10", "fixed", 10),
        ("fixed_20", "fixed", 20),
        ("uncertainty_0.1", "uncertainty", 0.1),
        ("uncertainty_0.125", "uncertainty", 0.125),
        ("uncertainty_0.2", "uncertainty", 0.2),
        ("uncertainty_0.25", "uncertainty", 0.25),
    ]

    results = []

    for method, kind, parameter in methods:
        rows = []

        for row in labels.itertuples(index=False):
            values = groups[
                (row.bio_id, row.sentence_id)
            ]

            assert len(values) == 20

            if kind == "fixed":
                used = int(parameter)
                score = float(np.mean(values[:used]))
            else:
                score, used = uncertainty_stop(
                    values, parameter
                )

            rows.append({
                "bio_id": row.bio_id,
                "sentence_id": row.sentence_id,
                "nonfactual": row.nonfactual,
                "severity": row.severity,
                "nli_score": score,
                "samples_used": used,
            })

        predictions = pd.DataFrame(rows)

        results.append(
            evaluate(predictions, method)
        )

    result = pd.DataFrame(results).sort_values(
        "avg_nli_per_sentence"
    )

    out = OUTPUT / "generation_cost_calibration.csv"
    result.to_csv(out, index=False)

    print("\n===== CALIBRATION: QUALITY AND COST =====")
    print(
        result.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSaved:", out)


if __name__ == "__main__":
    main()
