import argparse
import os
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL = "potsawee/deberta-v3-large-mnli"
INPUT = Path("data/processed/nli_pairs.parquet")
OUTPUT = Path("data/cache/nli_scores.parquet")

def save_checkpoint(df, scores, output):
    result = df[["bio_id", "sentence_id", "sample_id"]].iloc[:len(scores)].copy()
    result["contradiction_score"] = scores

    temporary = output.with_suffix(".tmp.parquet")
    result.to_parquet(temporary, index=False)
    os.replace(temporary, output)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    args = parser.parse_args()

    if args.batch_size < 1 or args.checkpoint_every < 1:
        raise ValueError("Batch size and checkpoint interval must be positive.")

    df = pd.read_parquet(INPUT).reset_index(drop=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    scores = []

    if OUTPUT.exists():
        existing = pd.read_parquet(OUTPUT)
        expected = df[["bio_id", "sentence_id", "sample_id"]].iloc[:len(existing)]
        actual = existing[["bio_id", "sentence_id", "sample_id"]]

        if len(existing) > len(df) or not expected.reset_index(drop=True).equals(
            actual.reset_index(drop=True)
        ):
            raise RuntimeError("Existing checkpoint does not match input rows.")

        scores = existing["contradiction_score"].tolist()
        print(f"Resuming from {len(scores)} completed comparisons.", flush=True)

    if len(scores) == len(df):
        print("All comparisons already completed.", flush=True)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable. Run this on a GPU compute node.")

    print(f"Loading {MODEL}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)
    model = model.to("cuda").eval()

    print(f"Total comparisons: {len(df)}", flush=True)
    print(f"Already completed: {len(scores)}", flush=True)

    start_time = time.perf_counter()
    last_checkpoint = len(scores)

    for i in range(len(scores), len(df), args.batch_size):
        batch = df.iloc[i:i + args.batch_size]

        inputs = tokenizer(
            batch["sentence"].tolist(),
            batch["sampled_passage"].tolist(),
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to("cuda")

        with torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[:, 1]

        scores.extend(probabilities.cpu().tolist())

        if (
            len(scores) - last_checkpoint >= args.checkpoint_every
            or len(scores) == len(df)
        ):
            save_checkpoint(df, scores, OUTPUT)
            last_checkpoint = len(scores)

            elapsed = time.perf_counter() - start_time
            print(
                f"Completed {len(scores):,}/{len(df):,} "
                f"({100 * len(scores) / len(df):.1f}%) "
                f"| Session elapsed: {elapsed / 60:.1f} min",
                flush=True,
            )

    print("SCORING COMPLETE", flush=True)
    print(f"Output: {OUTPUT}", flush=True)
    print(
        f"Peak GPU memory: "
        f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB",
        flush=True,
    )

if __name__ == "__main__":
    main()
