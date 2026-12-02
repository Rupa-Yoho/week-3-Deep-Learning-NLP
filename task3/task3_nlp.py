"""Task 3 - Classical NLP baseline (TF-IDF + LogReg) and word embeddings (GloVe).

Run: python make_dataset.py && python task3_nlp_baseline.py
"""
import re
import json
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
np.set_printoptions(linewidth=120)

# ---------------------------------------------------------------- load + clean
df = pd.read_csv("feedback.csv")
print(f"{len(df)} texts, classes: {df.label.value_counts().to_dict()}")


def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text) # drop punctuation, keep apostrophes
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return clean(text).split()


df["clean"] = df.text.map(clean)
print("example:", repr(df.text[0]), "->", df.clean[0], "->", tokenize(df.text[0]))

# same split is reused by Task 4 so the comparison is fair
train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df.label)
train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)
labels = sorted(df.label.unique())

# ---------------------------------------------------------------- TF-IDF + LR
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
    ("clf", LogisticRegression(max_iter=1000)),
])
t0 = time.perf_counter()
pipe.fit(train_df.clean, train_df.label)
tfidf_train_time = time.perf_counter() - t0

t0 = time.perf_counter()
pred = pipe.predict(test_df.clean)
tfidf_infer_time = (time.perf_counter() - t0) / len(test_df)

acc = accuracy_score(test_df.label, pred)
f1 = f1_score(test_df.label, pred, average="macro")
print(f"\nTF-IDF baseline: accuracy {acc:.2f}, macro F1 {f1:.2f}")
print(classification_report(test_df.label, pred, digits=3))
print("Confusion matrix (rows=true, cols=pred), order:", labels)
print(confusion_matrix(test_df.label, pred, labels=labels))

# top words per class (largest positive LR coefficients)
vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
coef = pipe.named_steps["clf"].coef_
print("\nTop 10 words per class:")
for i, c in enumerate(pipe.named_steps["clf"].classes_):
    print(f" {c:9s}:", ", ".join(vocab[np.argsort(coef[i])[::-1][:10]]))

json.dump({"accuracy": acc, "macro_f1": f1, "train_time_s": tfidf_train_time,
           "infer_time_per_text_s": tfidf_infer_time}, open("tfidf_metrics.json", "w"))

# ---------------------------------------------------------------- GloVe embeddings
import gensim.downloader as api
print("\nLoading glove-wiki-gigaword-50 ...")
try:
    kv = api.load("glove-wiki-gigaword-50")
except Exception as e:
    raise SystemExit(f"Could not download GloVe ({e}). Run this on a machine with internet access.")

for w in ("delivery", "good"):
    print(f"5 nearest to '{w}':", [(n, round(s, 3)) for n, s in kv.most_similar(w, topn=5)])
print("king - man + woman ->", kv.most_similar(positive=["king", "woman"], negative=["man"], topn=3))


def sent_vec(text):
    vecs = [kv[t] for t in tokenize(text) if t in kv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(kv.vector_size)


Xtr = np.vstack(train_df.text.map(sent_vec)); Xte = np.vstack(test_df.text.map(sent_vec))
glove_clf = LogisticRegression(max_iter=2000).fit(Xtr, train_df.label)
gp = glove_clf.predict(Xte)
g_acc, g_f1 = accuracy_score(test_df.label, gp), f1_score(test_df.label, gp, average="macro")
print(f"\nFeatures comparison (same split, LogReg):")
print(f" TF-IDF : accuracy {acc:.3f}, macro F1 {f1:.3f}")
print(f" Avg GloVe (50-d) : accuracy {g_acc:.3f}, macro F1 {g_f1:.3f}")