import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import average_precision_score, roc_auc_score

SEED = 2026
N_BOOT = 2000
MIN_SAMPLES = 3
MAX_SAMPLES = 20

OUTPUT = Path("data/results")
OUTPUT.mkdir(parents=True, exist_ok=True)

SEVERITY = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}

METHODS = {
    "fixed_3": ("fixed", 3),
    "fixed_5": ("fixed", 5),
    "fixed_20": ("fixed", 20),
    "uncertainty_0.25": ("uncertainty", 0.25),
    "uncertainty_0.1": ("uncertainty", 0.1),
}

PRIMARY = "uncertainty_0.25"
BASELINES = ["fixed_3", "fixed_5", "fixed_20"]
METRICS = ["auc_pr", "auroc", "spearman", "pearson"]


def uncertainty_stop(values, tolerance):
    for n in range(MIN_SAMPLES, MAX_SAMPLES + 1):
        observed = values[:n]
        mean = float(np.mean(observed))
        std = np.std(observed, ddof=1)
        half_width = 1.96 * std / np.sqrt(n)

        if half_width <= tolerance or n == MAX_SAMPLES:
            return mean, n

    raise RuntimeError("Stopping rule failed")


def calculate_metrics(data, method):
    passages = data.groupby("boot_bio").agg(
        prediction=(f"{method}_score", "mean"),
        severity=("severity", "mean"),
        max_samples=(f"{method}_used", "max"),
    )

    avg_nli = data[f"{method}_used"].mean()
    avg_generated = passages["max_samples"].mean()

    return {
        "auc_pr": average_precision_score(
            data["nonfactual"], data[f"{method}_score"]
        ),
        "auroc": roc_auc_score(
            data["nonfactual"], data[f"{method}_score"]
        ),
        "spearman": spearmanr(
            passages["prediction"], passages["severity"]
        ).statistic,
        "pearson": pearsonr(
            passages["prediction"], passages["severity"]
        ).statistic,
        "avg_nli_per_sentence": avg_nli,
        "nli_savings_pct": 100 * (1 - avg_nli / 20),
        "avg_generated_per_bio": avg_generated,
        "generation_savings_pct": 100 * (
            1 - avg_generated / 20
        ),
    }


def main():
    splits = json.loads(
        Path("data/processed/biography_splits.json").read_text()
    )
    test_ids = sorted(splits["test"])

    ds = load_from_disk("data/raw/wikibio_evaluation")
    scores = pd.read_parquet("data/cache/nli_scores.parquet")

    scores = scores[
        scores["bio_id"].isin(test_ids)
    ].sort_values(["bio_id", "sentence_id", "sample_id"])

    groups = {
        (int(b), int(s)): g["contradiction_score"].to_numpy()
        for (b, s), g in scores.groupby(
            ["bio_id", "sentence_id"]
        )
    }

    rows = []

    for bio_id in test_ids:
        for sid, annotation in enumerate(
            ds[bio_id]["annotation"]
        ):
            values = groups[(bio_id, sid)]
            assert len(values) == 20

            row = {
                "bio_id": bio_id,
                "sentence_id": sid,
                "severity": SEVERITY[annotation],
                "nonfactual": int(annotation != "accurate"),
            }

            for method, (kind, parameter) in METHODS.items():
                if kind == "fixed":
                    used = int(parameter)
                    score = float(np.mean(values[:used]))
                else:
                    score, used = uncertainty_stop(
                        values, parameter
                    )

                row[f"{method}_score"] = score
                row[f"{method}_used"] = used

            rows.append(row)

    df = pd.DataFrame(rows)

    by_bio = {
        bio_id: group.copy()
        for bio_id, group in df.groupby("bio_id")
    }

    def sample_bios(ids):
        chunks = []

        for new_id, original_id in enumerate(ids):
            chunk = by_bio[int(original_id)].copy()
            chunk["boot_bio"] = new_id
            chunks.append(chunk)

        return pd.concat(chunks, ignore_index=True)

    original = sample_bios(test_ids)

    summary = []

    for method in METHODS:
        result = calculate_metrics(original, method)
        result["method"] = method
        summary.append(result)

    summary = pd.DataFrame(summary)
    summary = summary[
        ["method", *METRICS,
         "avg_nli_per_sentence", "nli_savings_pct",
         "avg_generated_per_bio", "generation_savings_pct"]
    ]

    summary.to_csv(
        OUTPUT / "final_test_summary.csv", index=False
    )

    print("\n===== HELD-OUT TEST RESULTS =====")
    print("Test biographies:", len(test_ids))
    print("Test sentences:", len(df))
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    point = {
        method: calculate_metrics(original, method)
        for method in METHODS
    }

    rng = np.random.default_rng(SEED)
    differences = {
        baseline: {metric: [] for metric in METRICS}
        for baseline in BASELINES
    }

    print("\nRunning paired biography bootstrap...")

    for i in range(N_BOOT):
        sampled_ids = rng.choice(
            test_ids, size=len(test_ids), replace=True
        )
        boot = sample_bios(sampled_ids)

        adaptive = calculate_metrics(boot, PRIMARY)

        for baseline in BASELINES:
            fixed = calculate_metrics(boot, baseline)

            for metric in METRICS:
                differences[baseline][metric].append(
                    adaptive[metric] - fixed[metric]
                )

        if (i + 1) % 400 == 0:
            print(
                f"Completed {i + 1}/{N_BOOT}",
                flush=True
            )

    ci_rows = []

    for baseline in BASELINES:
        for metric in METRICS:
            values = differences[baseline][metric]
            low, high = np.percentile(
                values, [2.5, 97.5]
            )

            ci_rows.append({
                "comparison": f"{PRIMARY} - {baseline}",
                "metric": metric,
                "difference": (
                    point[PRIMARY][metric]
                    - point[baseline][metric]
                ),
                "ci_lower": low,
                "ci_upper": high,
                "ci_excludes_zero": bool(
                    low > 0 or high < 0
                ),
            })

    ci = pd.DataFrame(ci_rows)
    ci.to_csv(
        OUTPUT / "final_test_bootstrap.csv",
        index=False
    )

    df.to_csv(
        OUTPUT / "final_test_sentence_predictions.csv",
        index=False
    )

    print("\n===== PAIRED BOOTSTRAP RESULTS =====")
    print(
        ci.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSaved:")
    print(" - data/results/final_test_summary.csv")
    print(" - data/results/final_test_bootstrap.csv")
    print(" - data/results/final_test_sentence_predictions.csv")


if __name__ == "__main__":
    main()
