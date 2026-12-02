"""Task 4b - Fine-tune DistilBERT with the Trainer API and compare with the TF-IDF baseline.

Run (needs Hugging Face Hub access; a GPU / Colab makes it much faster):
    python make_dataset.py && python task3_nlp_baseline.py # creates train.csv, test.csv, tfidf_metrics.json
    python task4_finetune.py

Env vars: MODEL_NAME (default distilbert-base-uncased) EPOCHS (default 3) OUT_DIR (default model_out)
"""
import json
import os
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

MODEL_NAME = os.environ.get("MODEL_NAME", "distilbert-base-uncased")
EPOCHS = int(os.environ.get("EPOCHS", 3))
OUT_DIR = os.environ.get("OUT_DIR", "model_out")
set_seed(42)

train_df, test_df = pd.read_csv("train.csv"), pd.read_csv("test.csv")
labels = sorted(train_df.label.unique())
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for l, i in label2id.items()}

tok = AutoTokenizer.from_pretrained(MODEL_NAME)


class TextDataset(Dataset):
    def __init__(self, df):
        self.enc = tok(df.text.tolist(), truncation=True, max_length=64)
        self.y = df.label.map(label2id).tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.y[i]
        return item


train_ds, test_ds = TextDataset(train_df), TextDataset(test_df)


def compute_metrics(eval_pred):
    logits, y = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro")}


model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(labels), id2label=id2label, label2id=label2id)

args = TrainingArguments(
    output_dir="trainer_runs", num_train_epochs=EPOCHS, per_device_train_batch_size=16,
    per_device_eval_batch_size=32, learning_rate=5e-5, weight_decay=0.01,
    eval_strategy="epoch", save_strategy="no", logging_steps=10, report_to="none", seed=42)

trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=test_ds,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)

t0 = time.perf_counter()
trainer.train()
train_time = time.perf_counter() - t0
metrics = trainer.evaluate()
print("Final eval:", metrics)

trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)

# inference time per text (one at a time, as an API would see it)
model.eval()
dev = next(model.parameters()).device
t0 = time.perf_counter()
with torch.no_grad():
    for text in test_df.text:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=64).to(dev)
        model(**enc)
infer_time = (time.perf_counter() - t0) / len(test_df)

base = json.load(open("tfidf_metrics.json"))
rows = [
    ("TF-IDF + LogReg", base["accuracy"], base["macro_f1"], base["train_time_s"], base["infer_time_per_text_s"]),
    (f"{MODEL_NAME} fine-tuned ({EPOCHS} ep, {dev.type})", metrics["eval_accuracy"], metrics["eval_f1_macro"],
     train_time, infer_time),
]
table = "| Model | Accuracy | Macro F1 | Training time | Inference time / text |\n|---|---|---|---|---|\n"
for n, a, f, tt, it in rows:
    table += f"| {n} | {a:.3f} | {f:.3f} | {tt:.2f} s | {it*1000:.2f} ms |\n"
print("\n" + table)
open("comparison_table.md", "w").write(table)