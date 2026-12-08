import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path("data/results")
OUT.mkdir(parents=True, exist_ok=True)

N_RUNS = 1000
SEED = 447
MAX_N = 20

METHODS = [f"fixed_{k}" for k in range(1, 21)]
METHODS += ["uncertainty_0.25", "uncertainty_0.10"]

SEVERITY = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}

print("Loading cached scores and annotations...", flush=True)

ds = load_from_disk("data/raw/wikibio_evaluation")
cache = pd.read_parquet("data/cache/nli_scores.parquet")
cache = cache.sort_values(["bio_id", "sentence_id", "sample_id"])

bio_ids = sorted(cache.bio_id.unique())
bio_to_index = {int(b): i for i, b in enumerate(bio_ids)}

assert len(bio_ids) == 238

# Each row is one sentence; each column is a sampled passage.
score_rows = []
sentence_bios = []
labels = []
severities = []

for bio_id in bio_ids:
    bio_scores = cache[cache.bio_id == bio_id]
    annotations = ds[int(bio_id)]["annotation"]

    for sid, annotation in enumerate(annotations):
        values = bio_scores[
            bio_scores.sentence_id == sid
        ]["contradiction_score"].to_numpy()

        assert len(values) == MAX_N, (bio_id, sid, len(values))
        assert annotation in SEVERITY, annotation

        score_rows.append(values)
        sentence_bios.append(bio_to_index[int(bio_id)])
        labels.append(int(annotation != "accurate"))
        severities.append(SEVERITY[annotation])

scores = np.asarray(score_rows, dtype=np.float64)
sentence_bios = np.asarray(sentence_bios, dtype=np.int32)
labels = np.asarray(labels, dtype=np.int32)
severities = np.asarray(severities, dtype=np.float64)

n_sentences = len(scores)
n_bios = len(bio_ids)

assert scores.shape == (1908, 20)
assert np.isfinite(scores).all()

# Human severity is averaged within each biography.
counts = np.bincount(sentence_bios, minlength=n_bios)
human_bio = (
    np.bincount(
        sentence_bios, weights=severities, minlength=n_bios
    ) / counts
)

print(
    f"Loaded {n_bios} biographies, {n_sentences} sentences, "
    f"{scores.size} NLI scores",
    flush=True
)


def stopping_counts(matrix, tolerance):
    """Replay the original repeatedly checked uncertainty heuristic."""
    n = matrix.shape[0]
    used = np.full(n, MAX_N, dtype=np.int32)
    active = np.ones(n, dtype=bool)

    cumulative = np.cumsum(matrix, axis=1)
    cumulative_sq = np.cumsum(matrix * matrix, axis=1)

    for k in range(3, MAX_N):
        mean = cumulative[:, k - 1] / k
        variance = (
            cumulative_sq[:, k - 1] - k * mean * mean
        ) / (k - 1)
        std = np.sqrt(np.maximum(variance, 0))
        half_width = 1.96 * std / np.sqrt(k)

        stopping = active & (half_width <= tolerance)
        used[stopping] = k
        active[stopping] = False

    return used


def evaluate(matrix, run, original_order):
    cumulative = np.cumsum(matrix, axis=1)
    results = []

    for method in METHODS:
        if method.startswith("fixed_"):
            k = int(method.split("_")[1])
            used = np.full(n_sentences, k, dtype=np.int32)
        else:
            tolerance = float(method.split("_")[1])
            used = stopping_counts(matrix, tolerance)

        predictions = (
            cumulative[np.arange(n_sentences), used - 1] / used
        )

        passage_scores = (
            np.bincount(
                sentence_bios,
                weights=predictions,
                minlength=n_bios
            ) / counts
        )

        # Maximum stopping count within each biography.
        generated = np.zeros(n_bios, dtype=np.int32)
        np.maximum.at(generated, sentence_bios, used)

        avg_nli = float(used.mean())
        avg_generated = float(generated.mean())

        results.append({
            "run": run,
            "original_order": original_order,
            "method": method,
            "auc_pr": average_precision_score(
                labels, predictions
            ),
            "auroc": roc_auc_score(
                labels, predictions
            ),
            "spearman": spearmanr(
                passage_scores, human_bio
            ).statistic,
            "pearson": pearsonr(
                passage_scores, human_bio
            ).statistic,
            "avg_nli_per_sentence": avg_nli,
            "avg_generated_per_bio": avg_generated,
            "nli_savings_pct": 100 * (1 - avg_nli / 20),
            "generation_savings_pct": 100 * (
                1 - avg_generated / 20
            ),
        })

    return results


# Run zero: the original sample ordering.
original = pd.DataFrame(evaluate(scores, 0, True))
original.to_csv(
    OUT / "full_dataset_original_order.csv", index=False
)

print("\n===== FULL DATASET: ORIGINAL SAMPLE ORDER =====")
print(
    original[
        original.method.isin([
            "fixed_3", "fixed_5", "fixed_10", "fixed_20",
            "uncertainty_0.25", "uncertainty_0.10"
        ])
    ].to_string(index=False, float_format=lambda x: f"{x:.4f}"),
    flush=True
)

# Each biography gets its own random permutation.
# All sentences in that biography share the same permutation.
rng = np.random.default_rng(SEED)
all_runs = []

for run in range(1, N_RUNS + 1):
    orders = np.array([
        rng.permutation(MAX_N) for _ in range(n_bios)
    ])

    permuted = np.take_along_axis(
        scores, orders[sentence_bios], axis=1
    )

    all_runs.extend(evaluate(permuted, run, False))

    if run % 100 == 0:
        print(f"Completed {run}/{N_RUNS} permutations", flush=True)

        # Checkpoint every 100 runs.
        pd.DataFrame(all_runs).to_csv(
            OUT / "full_dataset_permutation_runs.csv",
            index=False
        )

runs = pd.DataFrame(all_runs)
runs.to_csv(
    OUT / "full_dataset_permutation_runs.csv", index=False
)

metrics = [
    "auc_pr", "auroc", "spearman", "pearson",
    "avg_nli_per_sentence", "avg_generated_per_bio",
    "nli_savings_pct", "generation_savings_pct"
]

summary = runs.groupby("method")[metrics].agg(
    ["mean", "std", "min", "max"]
)
summary.columns = [
    f"{metric}_{stat}" for metric, stat in summary.columns
]
summary = summary.reset_index()
summary.to_csv(
    OUT / "full_dataset_variance_summary.csv", index=False
)

# Compare fixed 5 against fixed 20 on the same permutations.
wide = runs.pivot(index="run", columns="method", values=metrics)

differences = []

for metric in ["auc_pr", "auroc", "spearman", "pearson"]:
    delta = (
        wide[(metric, "fixed_5")]
        - wide[(metric, "fixed_20")]
    )

    differences.append({
        "metric": metric,
        "mean_difference": delta.mean(),
        "std_difference": delta.std(),
        "p05": delta.quantile(0.05),
        "p50": delta.quantile(0.50),
        "p95": delta.quantile(0.95),
        "pct_fixed5_better": 100 * (delta > 0).mean(),
    })

comparison = pd.DataFrame(differences)
comparison.to_csv(
    OUT / "fixed5_vs_fixed20_order_robustness.csv",
    index=False
)

print("\n===== PERMUTATION MEAN AND STANDARD DEVIATION =====")

selected = summary[
    summary.method.isin([
        "fixed_3", "fixed_5", "fixed_10", "fixed_20",
        "uncertainty_0.25", "uncertainty_0.10"
    ])
]

columns = [
    "method",
    "auc_pr_mean", "auc_pr_std",
    "spearman_mean", "spearman_std",
    "avg_nli_per_sentence_mean",
    "avg_generated_per_bio_mean",
]

print(
    selected[columns].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    )
)

print("\n===== FIXED 5 VS FIXED 20: ORDER ROBUSTNESS =====")
print(
    comparison.to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    )
)

print("\nAll results saved in data/results/", flush=True)
