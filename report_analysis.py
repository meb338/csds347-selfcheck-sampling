from pathlib import Path
import pandas as pd
from matplotlib import pyplot as plt

root = Path(__file__).resolve().parent
out = root / "data/results"
dest = root / "figures"
dest.mkdir(exist_ok=True)
v = pd.read_csv(out/"full_dataset_variance_summary.csv")
v = v[v.method.str.startswith("fixed_")].copy()
v["k"] = v.method.str.split("_").str[-1].astype(int)
v = v.sort_values("k")
fig, ax = plt.subplots(figsize=(5.4,2.8))
ax.plot(v.k, v.auc_pr_mean, color="#00665f", marker="o", ms=3)
ax.fill_between(v.k,v.auc_pr_mean-v.auc_pr_std,v.auc_pr_mean+v.auc_pr_std,color="#a9d5cc",alpha=.6)
ax.set(xlabel="Sample passages per biography",ylabel="Sentence average precision",xticks=[1,3,5,10,15,20])
ax.grid(axis="y",alpha=.2)
fig.tight_layout()
fig.savefig(dest/"budget.pdf")
p = pd.read_csv(out/"final_test_sentence_predictions.csv")
print("Exploratory review of the 100 highest-risk sentences; ties broken by biography and sentence ID.")
for m in ["fixed_3","fixed_5","fixed_20","uncertainty_0.25","uncertainty_0.1"]:
    top=p.sort_values([m+"_score","bio_id","sentence_id"],ascending=[False,True,True]).head(100)
    print(m,top.severity.value_counts().sort_index().to_dict())

# Diagnostic panels for the main paper.
from sklearn.metrics import precision_recall_curve, roc_curve
methods = {"fixed_3":"Fixed 3", "fixed_5":"Fixed 5", "fixed_20":"Fixed 20",
           "uncertainty_0.25":"Adaptive .25", "uncertainty_0.1":"Adaptive .10"}
def panels(name, draw):
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 5.8), layout="constrained")
    draw(axes)
    for ax in axes:
        ax.grid(axis="y", alpha=.18)
    fig.savefig(dest / (name+".pdf"))
    plt.close(fig)

def discrimination(axes):
    for method, label in methods.items():
        s = p[method+"_score"]
        pr, re, _ = precision_recall_curve(p.nonfactual,s)
        fp,tp,_ = roc_curve(p.nonfactual,s)
        axes[0].plot(re,pr,label=label,lw=1)
        axes[1].plot(fp,tp,lw=1)
    axes[0].set(xlabel="Recall",ylabel="Precision")
    axes[1].set(xlabel="False-positive rate",ylabel="True-positive rate")
    axes[0].legend(ncol=2,fontsize=8)
panels("ranking",discrimination)

def stopping(axes):
    for ax,method in zip(axes,["uncertainty_0.25","uncertainty_0.1"]):
        col=method+"_used"
        for series,label in [(p[col],"Sentences"),(p.groupby("bio_id")[col].max(),"Biographies")]:
            ax.step(range(1,21),[(series>=k).mean()*100 for k in range(1,21)],where="mid",label=label)
        ax.set(xlabel="Sample number",ylabel="Percent still requiring sample",title=methods[method])
        ax.legend()
panels("stopping",stopping)

runs=pd.read_csv(out/"full_dataset_permutation_runs.csv")
def selection(axes):
    for ax,metric in zip(axes,["auc_pr","spearman"]):
        for method in ["fixed_3","fixed_5","fixed_10"]:
            vals=runs.loc[runs.method==method,metric]
            ax.hist(vals,bins=25,histtype="step",label=method.replace("_"," "))
        ax.axvline(runs.loc[runs.method=="fixed_20",metric].iloc[0],color="black",ls="--",label="fixed 20")
        ax.set(xlabel={"auc_pr":"Sentence average precision","spearman":"Biography Spearman correlation"}[metric],ylabel="Permutation count")
        ax.legend(fontsize=8)
panels("selection",selection)

boot=pd.read_csv(out/"fixed5_vs_fixed20_bootstrap_replicates.csv")
def bootstrap(axes):
    for ax,metric in zip(axes,["auc_pr","spearman"]):
        vals=boot["diff_"+metric]
        ax.hist(vals,bins=35,color="#40867d")
        ax.axvline(0,color="black")
        for bound in vals.quantile([.025,.975]):
            ax.axvline(bound,color="#963a27",ls="--")
        ax.set(xlabel="Fixed 5 minus fixed 20 ("+metric.replace("auc_pr","average precision")+")",ylabel="Bootstrap count")
panels("resampling",bootstrap)

def review(axes):
    for method,label in methods.items():
        ranked=p.sort_values([method+"_score","bio_id","sentence_id"],ascending=[False,True,True])
        for ax,values in zip(axes,[ranked.nonfactual,ranked.severity.eq(ranked.severity.max())]):
            ax.plot(range(1,201),values.iloc[:200].cumsum(),label=label)
    axes[0].set(xlabel="Sentences reviewed",ylabel="Annotated inaccuracies found")
    axes[1].set(xlabel="Sentences reviewed",ylabel="Highest-severity sentences found")
    axes[0].legend(fontsize=8)
panels("review",review)
