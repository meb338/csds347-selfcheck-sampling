import time
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL = "potsawee/deberta-v3-large-mnli"
N = 100
BATCH_SIZE = 4

df = pd.read_parquet(
    "data/processed/nli_pairs.parquet"
).head(N)

print("Loading model...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL)
model = model.to("cuda").eval()

scores = []
start = time.perf_counter()

for start_idx in range(0, len(df), BATCH_SIZE):
    batch = df.iloc[start_idx:start_idx + BATCH_SIZE]

    inputs = tokenizer(
        batch["sentence"].tolist(),
        batch["sampled_passage"].tolist(),
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    ).to("cuda")

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[:, 1]

    scores.extend(probabilities.cpu().tolist())

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

print(f"Comparisons: {len(scores)}")
print(f"Elapsed: {elapsed:.2f} seconds")
print(f"Throughput: {len(scores)/elapsed:.2f} pairs/sec")
print(f"Estimated full scoring: {38160/len(scores)*elapsed/60:.1f} minutes")
print(f"Peak GPU memory: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
print("First 10 scores:", [round(x, 4) for x in scores[:10]])
