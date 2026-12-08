from datasets import load_dataset
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

RAW.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)

print("Downloading WikiBio GPT-3 hallucination dataset...")

ds = load_dataset(
    "potsawee/wiki_bio_gpt3_hallucination",
    split="evaluation"
)

ds.save_to_disk(str(RAW / "wikibio_evaluation"))

print("Biographies:", len(ds))
print("Columns:", ds.column_names)

rows = []
metadata = []

for bio_id, example in enumerate(ds):
    sentences = example["gpt3_sentences"]
    samples = example["gpt3_text_samples"]
    annotations = example["annotation"]

    if len(samples) != 20:
        print(f"WARNING: Biography {bio_id} has {len(samples)} samples")

    metadata.append({
        "bio_id": bio_id,
        "n_sentences": len(sentences),
        "n_samples": len(samples),
        "annotation": annotations
    })

    for sentence_id, sentence in enumerate(sentences):
        for sample_id, passage in enumerate(samples):
            rows.append({
                "bio_id": bio_id,
                "sentence_id": sentence_id,
                "sample_id": sample_id,
                "sentence": sentence,
                "sampled_passage": passage
            })

pairs = pd.DataFrame(rows)

pairs.to_parquet(
    PROCESSED / "nli_pairs.parquet",
    index=False
)

with open(PROCESSED / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2, default=str)

print("Total sentence-sample pairs:", len(pairs))
print("Saved:", PROCESSED / "nli_pairs.parquet")
print("Preparation complete.")
