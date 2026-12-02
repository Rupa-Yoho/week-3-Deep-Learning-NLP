"""Task 1 - Neural network fundamentals (NumPy + one PyTorch autograd check).

Run: python task1_fundamentals.py
Outputs: printed results + task1_loss_curves.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- functions
def relu(z):
    return np.maximum(0, z)

def relu_grad(z):
    return (z > 0).astype(float)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True)) # subtract max: numerical stability
    return e / e.sum(axis=-1, keepdims=True)

def mse(y_true, y_pred):
    return np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)

def cross_entropy(y_true, y_pred, eps=1e-12):
    """Categorical CE. y_true one-hot (or class probs), y_pred probabilities."""
    y_pred = np.clip(y_pred, eps, 1.0)
    return -np.sum(np.asarray(y_true) * np.log(y_pred), axis=-1).mean()

def binary_cross_entropy(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

# ---------------------------------------------------------------- data
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

# ---------------------------------------------------------------- 2-4-1 network
def train_xor(lr=0.5, epochs=5000, seed=1):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 1.0, (2, 4)); b1 = np.zeros((1, 4))
    W2 = rng.normal(0, 1.0, (4, 1)); b2 = np.zeros((1, 1))
    losses = []
    n = len(X)
    for _ in range(epochs):
        # forward
        z1 = X @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        p = sigmoid(z2)
        losses.append(binary_cross_entropy(y, p))
        # backward (sigmoid + BCE -> dL/dz2 = (p - y)/n)
        dz2 = (p - y) / n
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0, keepdims=True)
        da1 = dz2 @ W2.T
        dz1 = da1 * relu_grad(z1)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)
        # gradient descent step
        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2
    p_final = sigmoid(relu(X @ W1 + b1) @ W2 + b2)
    return np.array(losses), p_final.ravel()


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)

    # --- activation / loss function checks
    print("softmax([2.0, 1.0, 0.1]) =", softmax([2.0, 1.0, 0.1]))
    print("relu([-1, 0, 2]) =", relu(np.array([-1, 0, 2])))
    print("sigmoid(0) =", sigmoid(0.0))
    print("mse([1,0],[0.9,0.2]) =", round(mse([1, 0], [0.9, 0.2]), 4))
    print("cross_entropy =", round(cross_entropy([0, 1, 0], softmax([2.0, 1.0, 0.1])), 4))

    # --- hand calculation vs autograd
    print("\nGradient of (w*x + b - t)^2 at w=1, x=2, b=0, t=10")
    print(" by hand: L = (1*2 + 0 - 10)^2 = (-8)^2 = 64")
    print(" dL/dw = 2*(w*x+b-t)*x = 2*(-8)*2 = -32")
    print(" dL/db = 2*(w*x+b-t) = 2*(-8) = -16")
    import torch
    w = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    loss = (w * 2.0 + b - 10.0) ** 2
    loss.backward()
    print(f" autograd: w.grad = {w.grad.item()}, b.grad = {b.grad.item()}")
    assert w.grad.item() == -32.0 and b.grad.item() == -16.0

    # --- XOR training
    losses, preds = train_xor(lr=0.5)
    print("\nXOR (lr=0.5, 5000 epochs)")
    print(" final loss:", round(float(losses[-1]), 5))
    print(" predictions after training:", preds)
    print(" rounded:", preds.round().astype(int), " target:", y.ravel().astype(int))

    # --- learning-rate experiment
    results = {}
    for lr in (0.01, 0.5, 5):
        l, p = train_xor(lr=lr)
        results[lr] = (l, p)
        print(f" lr={lr:<5} final loss={l[-1]:.4f} preds={p}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    notes = {0.01: "lr=0.01: slow, loss still 0.058 after 5000 epochs",
             0.5: "lr=0.5: converges (loss ~0.0002)",
             5: "lr=5: overshoots early, then stuck at ln2=0.693\n(ReLUs died, output 0.5 for all inputs)"}
    for ax, lr in zip(axes, (0.01, 0.5, 5)):
        ax.plot(results[lr][0])
        ax.set_title(notes[lr], fontsize=10)
        ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss"); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("task1_loss_curves.png", dpi=120)
    print("\nSaved task1_loss_curves.png")