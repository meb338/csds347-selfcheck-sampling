"""Verify published tables from saved per-sentence and replicate outputs."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

root = Path(__file__).resolve().parent
out = root / "data/results"
splits = json.loads((root / "data/processed/biography_splits.json").read_text())
sets = [set(ids) for ids in splits.values()]
assert sum(map(len, sets)) == len(set.union(*sets)) == 238
pred = pd.read_csv(out / "final_test_sentence_predictions.csv")
assert set(pred.bio_id) == set(splits["test"]) and len(sets[-1]) == 95
assert not pred.duplicated(["bio_id", "sentence_id"]).any()
summary = pd.read_csv(out / "final_test_summary.csv").set_index("method")
for method, expected in summary.iterrows():
    score, used = method + "_score", method + "_used"
    bio = pred.groupby("bio_id")[[score, "severity"]].mean()
    got = [average_precision_score(pred.nonfactual, pred[score]),
           roc_auc_score(pred.nonfactual, pred[score]),
           spearmanr(bio[score], bio.severity).statistic,
           pearsonr(bio[score], bio.severity).statistic,
           pred[used].mean(), pred.groupby("bio_id")[used].max().mean()]
    np.testing.assert_allclose(got, expected[["auc_pr","auroc","spearman","pearson","avg_nli_per_sentence","avg_generated_per_bio"]], atol=1e-10)
    print(method, "AP, AUROC, Spearman, Pearson, checks/sentence, passages/bio:", *[round(x,4) for x in got])
runs = pd.read_csv(out / "full_dataset_permutation_runs.csv")
ap = runs.pivot(index="run", columns="method", values="auc_pr")
assert len(ap) == 1000
rho = runs.pivot(index="run", columns="method", values="spearman")
print("Mean AP:", ap[["fixed_5","fixed_10","fixed_20"]].mean().to_dict())
print("Fixed 5 Spearman wins:", (rho.fixed_5 > rho.fixed_20).sum(), "of", len(rho))
boot = pd.read_csv(out / "fixed5_vs_fixed20_bootstrap_replicates.csv")
assert len(boot) == 2000
bs = pd.read_csv(out / "fixed5_vs_fixed20_bootstrap_summary.csv").set_index("metric")
for metric in bs.index:
    ci = boot["diff_"+metric].quantile([.025,.975])
    np.testing.assert_allclose(ci, bs.loc[metric,["ci_lower","ci_upper"]].astype(float), atol=1e-10)
print("Verified paired intervals for", len(bs), "metrics.")
