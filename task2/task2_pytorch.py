"""Task 2 - PyTorch training pipeline on the breast cancer dataset.

Run: python task2_pytorch_pipeline.py
"""
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------- data
data = load_breast_cancer()
X_train, X_val, y_train, y_val = train_test_split(
    data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target)

# fit the scaler on TRAIN only (no leakage from validation data)
scaler = StandardScaler().fit(X_train)
X_train_s, X_val_s = scaler.transform(X_train), scaler.transform(X_val)


class CsvDataset(Dataset):
    """Wraps a feature matrix and label vector as tensors."""
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


train_loader = DataLoader(CsvDataset(X_train_s, y_train), batch_size=32, shuffle=True)
val_loader = DataLoader(CsvDataset(X_val_s, y_val), batch_size=32, shuffle=False)


# ---------------------------------------------------------------- model
class MLP(nn.Module):
    def __init__(self, in_features=30, hidden=(32, 16), dropout=0.3):
        super().__init__()
        layers, prev = [], in_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1)) # one logit; sigmoid is inside the loss
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        pred = (torch.sigmoid(model(xb)) > 0.5).float()
        correct += (pred == yb).sum().item()
        total += len(yb)
    return correct / total


if __name__ == "__main__":
    model = MLP()
    print(f"Params: {count_params(model):,}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    EPOCHS, PATIENCE = 40, 8
    best_acc, best_epoch, best_state, wait = 0.0, 0, None, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad() # 1. clear old gradients
            loss = criterion(model(xb), yb) # 2-3. forward + loss
            loss.backward() # 4. backprop
            optimizer.step() # 5. update weights
            running += loss.item() * len(yb)
        train_loss = running / len(train_loader.dataset)
        val_acc = evaluate(model, val_loader)
        history.append((epoch, train_loss, val_acc))
        print(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val acc {val_acc:.4f}")

        # early stopping on validation accuracy (ties keep the earlier epoch)
        if val_acc > best_acc:
            best_acc, best_epoch, best_state, wait = val_acc, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break

    model.load_state_dict(best_state)
    print(f"\nParams: {count_params(model):,} | Best val accuracy {best_acc:.4f} at epoch {best_epoch}")

    # ---- save / reload / prove identical
    torch.save(model.state_dict(), "mlp_breast_cancer.pt")
    reloaded = MLP()
    reloaded.load_state_dict(torch.load("mlp_breast_cancer.pt"))
    reloaded.eval()
    acc_original = evaluate(model, val_loader)
    acc_reloaded = evaluate(reloaded, val_loader)
    with torch.no_grad():
        model.eval()
        Xv = torch.tensor(X_val_s, dtype=torch.float32)
        same_outputs = torch.equal(model(Xv), reloaded(Xv))
    print(f"Original accuracy: {acc_original:.4f} | Reloaded model accuracy: {acc_reloaded:.4f} "
          f"({'identical' if acc_original == acc_reloaded else 'DIFFERENT'}); "
          f"logits bit-identical: {same_outputs}")

    # ---- scikit-learn logistic regression comparison
    lr = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
    lr_acc = lr.score(X_val_s, y_val)
    print(f"Logistic regression val accuracy: {lr_acc:.4f}")
    print(f"MLP val accuracy: {acc_reloaded:.4f}")
    print(f"(validation set has {len(y_val)} samples, so one sample = {1/len(y_val):.3f} accuracy)")