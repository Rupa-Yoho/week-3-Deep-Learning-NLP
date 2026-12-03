# Week 3 Assessment: Deep Learning + NLP

**Folders:** `task1/` to `task4/` (scripts and outputs), `task3/` also holds the dataset files.
**How it ran:** Tasks 1-3 and the Task 4 demo locally in VS Code. Task 4 fine-tuning in Google Colab (CPU). The API runs locally with `uvicorn app:app --port 8000` from `task4/`.

## Task 1: Fundamentals
- softmax([2.0, 1.0, 0.1]) = [0.659 0.242 0.099]
- Autograd: w.grad = -32.0, b.grad = -16.0 (matches the hand calculation)
- NumPy 2-4-1 network learns XOR (lr=0.5, 5000 epochs). lr=0.01 is slow; lr=5 fails (ReLUs die, loss stuck at 0.693).

**Dropout:** randomly switches off some neurons during training so they cannot rely on each other, which reduces overfitting. It is turned off at evaluation time.
**BatchNorm:** normalises each layer's inputs per mini-batch, which makes training faster and more stable. At evaluation it uses running averages.
**Early stopping:** stops training when validation performance has not improved for several epochs. It prevents overfitting and keeps the best weights.

## Task 2: PyTorch pipeline
Breast cancer data, MLP (Linear, BatchNorm, ReLU, Dropout), Adam, early stopping. The saved model reloads with identical accuracy. Numbers are in `task2/task2_output.txt`. Logistic regression performs about the same, so the MLP has no real advantage here.

## Task 3: TF-IDF baseline and embeddings
Synthetic dataset of 420 feedback texts (so scores are optimistic). TF-IDF + LogReg: accuracy 0.857, macro F1 0.856. GloVe: king - man + woman = queen. Averaged GloVe vectors score lower than TF-IDF. Details are in `task3/task3_output.txt`.

## Task 4: Transformers
| Model | Accuracy | Macro F1 | Training time | Inference time / text |
|---|---|---|---|---|
| TF-IDF + LogReg | 0.857 | 0.856 | 0.06 s | 0.08 ms |
| DistilBERT fine-tuned (3 ep, CPU) | 0.988 | 0.988 | 122.71 s | 48.32 ms |

DistilBERT is more accurate but far slower. The data is small and synthetic, so 0.988 is probably optimistic.

Fine-tuning was run in Google Colab (see `task4/Task4_finetune.ipynb`). The free GPU was not available at the time, so it ran on Colab's CPU (122.71 s for 3 epochs). The saved model was then downloaded and served locally with FastAPI.

**API:** `POST /predict` returns `{"label", "confidence"}`, for example `positive`, 0.8951 (200). Empty text returns 422. Screenshots: `api_response_200.png`, `api_response_text.png`.

**BERT vs GPT:**
1. BERT is an encoder: it reads text in both directions and is trained with masked words.
2. GPT is a decoder: it reads left to right and is trained to predict the next word.
3. Encoders give a good summary of the whole text, so they suit classification.
4. GPT can classify too, but it is bigger, slower and costlier for a fixed set of labels.
5. For this task I would use DistilBERT: small, fast and easy to fine-tune on a few hundred examples.