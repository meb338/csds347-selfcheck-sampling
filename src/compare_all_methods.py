import pandas as pd
from pathlib import Path

results_dir = Path("data/results")

fixed_and_stability = pd.read_csv(
    results_dir / "calibration_comparison.csv"
)

uncertainty = pd.read_csv(
    results_dir / "uncertainty_calibration.csv"
)

columns = [
    "method",
    "avg_samples",
    "auc_pr",
    "auroc",
    "spearman",
    "nli_savings_pct",
]

combined = pd.concat(
    [
        fixed_and_stability[columns],
        uncertainty[columns],
    ],
    ignore_index=True,
)

combined = combined.sort_values("avg_samples")

print("\n===== ALL METHODS: CALIBRATION =====")
print(
    combined[
        ["method", "avg_samples", "auc_pr",
         "spearman", "nli_savings_pct"]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

# Compare adaptive methods against fixed methods
# at an equal or smaller computational budget.
fixed = combined[
    combined["method"].str.startswith("fixed_")
]

adaptive = combined[
    ~combined["method"].str.startswith("fixed_")
]

comparisons = []

for row in adaptive.itertuples(index=False):
    # Fixed budget rounded up to the adaptive average.
    import math
    k = math.ceil(row.avg_samples)

    baseline = fixed[
        fixed["method"] == f"fixed_{k}"
    ].iloc[0]

    comparisons.append({
        "adaptive_method": row.method,
        "adaptive_samples": row.avg_samples,
        "fixed_method": baseline["method"],
        "fixed_samples": baseline["avg_samples"],
        "auc_pr_difference": row.auc_pr - baseline["auc_pr"],
        "spearman_difference": row.spearman - baseline["spearman"],
    })

comparison = pd.DataFrame(comparisons)

print("\n===== ADAPTIVE VS NEAREST HIGHER FIXED BUDGET =====")
print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

combined.to_csv(
    results_dir / "all_methods_calibration.csv",
    index=False,
)

comparison.to_csv(
    results_dir / "adaptive_vs_fixed_calibration.csv",
    index=False,
)

print("\nResults saved.")
