# Sampling budgets for SelfCheckGPT-NLI
Solo CSDS 347 project by Matthew Berner. Run commands from the repository root. All original Markov outputs are in data/results. The same 95 designated test biographies were consulted during exploratory method selection. Treat results on that split as internal comparisons.

## Quick reproduction on CPU
Create a Python 3.11+ virtual environment, activate it, and run:
```sh
python -m pip install -r requirements-quick.txt
python verify_results.py
```
This takes seconds after installation. It recomputes the sentence AP and AUROC, biography Spearman and Pearson, and both workload counts from the original per-sentence predictions. It checks the four paired bootstrap intervals from the 2,000 saved replicates and aggregates the 1,000 passage permutations. Expected fixed-5 AP: 0.9136 on the designated test split. Fixed-20 AP: 0.9201 there and 0.9250 across all biographies. Expect 44/1,000 Spearman wins for fixed 5.

## Regenerate analyses from the included NLI cache
Install the quick requirements, then run `python -m pip install datasets pyarrow`. The archived dataset, split identifiers, and score cache are included. Run the following commands independently from the project root. Original scripts write their outputs under data/results; use a fresh checkout when comparing to the saved versions.
| Analysis | Command |
|---|---|
| Published fixed-20 baseline | python src/evaluate_baseline.py |
| Mean-stability sweep | python src/adaptive_experiment.py |
| Uncertainty calibration | python src/uncertainty_experiment.py |
| Calibration cost | python src/generation_cost_analysis.py |
| Final comparison and adaptive bootstrap | python src/final_test_evaluation.py |
| Full fixed-budget sweep and 1,000 permutations (seed 447) | python src/full_dataset_robustness.py |
| Original-order paired bootstrap (2,000 repeats, seed 44720) | python src/bootstrap_fixed5_vs_fixed20.py |

## Original model inference
The public [WikiBio evaluation data](https://huggingface.co/datasets/potsawee/wiki_bio_gpt3_hallucination) include generated passages and annotations. [Manakul, Liusie and Gales](https://aclanthology.org/2023.emnlp-main.557/) introduced the baseline. The [checkpoint](https://huggingface.co/potsawee/deberta-v3-large-mnli) is fetched by Transformers. Project scripts live in src; upstream dependencies and models are obtained from their original distributors. No baseline model was trained for this study.

To rebuild from scratch, use a separate checkout with an empty data directory. Install CUDA-enabled PyTorch appropriate for the GPU, plus transformers, sentencepiece, datasets, pyarrow, and the quick requirements. Run in order:
```sh
python src/prepare_dataset.py
python src/create_splits.py
python src/score_nli.py --batch-size 4 --checkpoint-every 500
python src/evaluate_baseline.py
```
The scorer resumes an existing cache. Markov requested one GPU, four CPU cores and 16 GB RAM; the log reports 17.2 minutes for 38,160 comparisons and 1.91 GB peak GPU memory. This timing excludes original GPT-3 text generation. Exact GPU model and per-policy end-to-end latency are unverified. The historical run_nli.sbatch assumes Matthew's cluster environment; use the Python commands on other systems. Full CPU analysis times depend on hardware. The quick path was verified from prediction and replicate files; GPU inference was not repeated during packaging.

## Report figures and review-yield counts
Install matplotlib with `python -m pip install matplotlib` and run `python report_analysis.py` from the repository root. This single CPU command regenerates all six report figures in figures/ and prints the severity counts for the top-100 comparison.
