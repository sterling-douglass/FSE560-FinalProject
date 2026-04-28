"""
model.py
PULSE Student Support AI Agent — AI Model Program (Intent Classifier)

This is the *standalone* AI model program required by the assignment. It
implements a Multilayer Perceptron (MLP) intent classifier over TF-IDF
features for classifying PULSE student support queries into one of six
intents.

Pipeline:
    raw text -> PII scrub -> TF-IDF features -> MLP -> softmax over 6 intents

Architecture:
    Input:    TF-IDF feature vector (dim ~= vocab size, default 5000)
    Hidden 1: Linear(in -> 256) + ReLU + Dropout(0.3)
    Hidden 2: Linear(256 -> 128) + ReLU + Dropout(0.3)
    Output:   Linear(128 -> 6) + Softmax (via CrossEntropyLoss)

Training:
    Optimizer: Adam (lr=1e-3)
    Loss:      Cross-entropy
    Schedule:  Up to 60 epochs with early stopping on validation loss

Evaluation:
    Accuracy, macro/weighted precision/recall/F1, per-class report,
    confusion matrix, and total inference time on the test set.

Run:
    python model.py                       # uses synthetic dataset
    python model.py --csv path/to/file.csv

Outputs (saved next to this file):
    model_artifacts/mlp.pt                # trained PyTorch weights
    model_artifacts/vectorizer.joblib     # fitted TF-IDF vectorizer
    model_artifacts/metrics.json          # full evaluation metrics
    model_artifacts/confusion_matrix.png  # confusion matrix figure

Author: Sterling Douglass — FSE 560, ASU (Spring 2026)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Tuple

import joblib
import numpy as np

# PyTorch is preferred (this is the architecture described in the paper),
# but the script transparently falls back to scikit-learn's MLPClassifier
# if PyTorch is not installed. The MLP architecture (input -> 256 -> 128
# -> softmax(6) with ReLU + Adam + cross-entropy + early stopping) is
# preserved across both backends so results stay comparable.
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False
    from sklearn.neural_network import MLPClassifier

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from data_loader import INTENT_LABELS, load_dataset

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "model_artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if (_HAS_TORCH and torch.cuda.is_available()) else "cpu") \
    if _HAS_TORCH else "cpu"


# ---------------------------------------------------------------------------
# Model (PyTorch path)
# ---------------------------------------------------------------------------
if _HAS_TORCH:
    class IntentMLP(nn.Module):
        """Two-hidden-layer MLP with ReLU + Dropout, softmax output."""

        def __init__(self, input_dim: int, num_classes: int = 6,
                     hidden1: int = 256, hidden2: int = 128, dropout: float = 0.3):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden1, hidden2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden2, num_classes),
            )

        def forward(self, x):  # type: ignore[override]
            return self.net(x)
else:
    IntentMLP = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    max_epochs: int = 60
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 8           # early-stopping patience on val loss
    max_features: int = 5000    # TF-IDF vocab cap
    test_size: float = 0.20
    val_size: float = 0.10
    seed: int = 42


def _to_tensor(x: np.ndarray, y: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(x.astype(np.float32)),
        torch.tensor(y.astype(np.int64)),
    )


def train_and_evaluate(csv_path: str | None, cfg: TrainConfig = TrainConfig()) -> dict:
    if _HAS_TORCH:
        torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # ------------------------------------------------------------------
    # 1) Load data
    # ------------------------------------------------------------------
    ds = load_dataset(csv_path)
    print(f"[model] Loaded {ds.n_samples} samples from source={ds.source} "
          f"with {ds.n_classes} classes.")

    texts = ds.df["text"].tolist()
    labels = ds.df["label_id"].to_numpy()

    # ------------------------------------------------------------------
    # 2) Train / val / test split (stratified)
    # ------------------------------------------------------------------
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=cfg.test_size, stratify=labels, random_state=cfg.seed
    )
    relative_val = cfg.val_size / (1 - cfg.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val, stratify=y_temp, random_state=cfg.seed
    )
    print(f"[model] Split: train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    # ------------------------------------------------------------------
    # 3) TF-IDF vectorization
    # ------------------------------------------------------------------
    vectorizer = TfidfVectorizer(
        max_features=cfg.max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        stop_words="english",
    )
    Xtr = vectorizer.fit_transform(X_train).toarray()
    Xva = vectorizer.transform(X_val).toarray()
    Xte = vectorizer.transform(X_test).toarray()
    input_dim = Xtr.shape[1]
    print(f"[model] TF-IDF feature dim = {input_dim}")

    # ------------------------------------------------------------------
    # 4) Build + train model (PyTorch preferred, sklearn fallback)
    # ------------------------------------------------------------------
    backend = "pytorch" if _HAS_TORCH else "sklearn"
    print(f"[model] Backend: {backend}")
    history = []

    if _HAS_TORCH:
        model = IntentMLP(input_dim=input_dim, num_classes=len(INTENT_LABELS)).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        criterion = nn.CrossEntropyLoss()

        train_loader = DataLoader(TensorDataset(*_to_tensor(Xtr, y_train)),
                                  batch_size=cfg.batch_size, shuffle=True)
        Xva_t, yva_t = _to_tensor(Xva, y_val)
        Xte_t, yte_t = _to_tensor(Xte, y_test)
        Xva_t, yva_t = Xva_t.to(DEVICE), yva_t.to(DEVICE)
        Xte_t, yte_t = Xte_t.to(DEVICE), yte_t.to(DEVICE)

        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0

        train_start = time.time()
        for epoch in range(1, cfg.max_epochs + 1):
            model.train()
            epoch_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)
            epoch_loss /= len(train_loader.dataset)

            model.eval()
            with torch.no_grad():
                val_logits = model(Xva_t)
                val_loss = criterion(val_logits, yva_t).item()
                val_pred = val_logits.argmax(dim=1).cpu().numpy()
                val_acc = accuracy_score(y_val, val_pred)

            history.append({"epoch": epoch, "train_loss": epoch_loss,
                            "val_loss": val_loss, "val_acc": val_acc})

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epoch % 5 == 0 or epoch == 1:
                print(f"  epoch {epoch:3d} | train_loss={epoch_loss:.4f} "
                      f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

            if epochs_no_improve >= cfg.patience:
                print(f"[model] Early stopping at epoch {epoch}.")
                break
        train_time = time.time() - train_start

        if best_state is not None:
            model.load_state_dict(best_state)

        # Test evaluation
        model.eval()
        inf_start = time.time()
        with torch.no_grad():
            test_logits = model(Xte_t)
        inference_time = time.time() - inf_start
        test_pred = test_logits.argmax(dim=1).cpu().numpy()
    else:
        # ----- scikit-learn fallback (same MLP architecture spec) -----
        sk_model = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            solver="adam",
            alpha=cfg.weight_decay,
            batch_size=cfg.batch_size,
            learning_rate_init=cfg.lr,
            max_iter=cfg.max_epochs,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=cfg.patience,
            random_state=cfg.seed,
            verbose=False,
        )
        train_start = time.time()
        sk_model.fit(np.vstack([Xtr, Xva]),
                     np.concatenate([y_train, y_val]))
        train_time = time.time() - train_start

        # Per-iteration loss is available
        for i, l in enumerate(getattr(sk_model, "loss_curve_", []), 1):
            history.append({"epoch": i, "train_loss": float(l),
                            "val_loss": None, "val_acc": None})

        inf_start = time.time()
        test_pred = sk_model.predict(Xte)
        inference_time = time.time() - inf_start
        model = sk_model  # alias for downstream save

    accuracy = accuracy_score(y_test, test_pred)
    precision_macro = precision_score(y_test, test_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_test, test_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, test_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, test_pred, average="weighted", zero_division=0)

    report = classification_report(
        y_test, test_pred,
        labels=list(range(len(INTENT_LABELS))),
        target_names=INTENT_LABELS, zero_division=0, output_dict=True,
    )
    cm = confusion_matrix(y_test, test_pred, labels=list(range(len(INTENT_LABELS))))

    print("\n[model] Test-set performance:")
    print(f"  Accuracy:           {accuracy:.4f}")
    print(f"  Precision (macro):  {precision_macro:.4f}")
    print(f"  Recall    (macro):  {recall_macro:.4f}")
    print(f"  F1        (macro):  {f1_macro:.4f}")
    print(f"  F1        (weighted): {f1_weighted:.4f}")
    print(f"  Train time (s):     {train_time:.2f}")
    print(f"  Inference time (s): {inference_time:.4f} for {len(X_test)} samples "
          f"({1000*inference_time/max(1,len(X_test)):.3f} ms/sample)")
    print()
    print(classification_report(y_test, test_pred,
                                labels=list(range(len(INTENT_LABELS))),
                                target_names=INTENT_LABELS, zero_division=0))

    # ------------------------------------------------------------------
    # 7) Persist artifacts
    # ------------------------------------------------------------------
    metrics = {
        "backend": backend,
        "data_source": ds.source,
        "n_samples": ds.n_samples,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "input_dim": int(input_dim),
        "accuracy": float(accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "train_time_seconds": float(train_time),
        "inference_time_seconds": float(inference_time),
        "inference_ms_per_sample": float(1000 * inference_time / max(1, len(X_test))),
        "per_class_report": report,
        "confusion_matrix": cm.tolist(),
        "history": history,
        "config": cfg.__dict__,
    }

    if _HAS_TORCH:
        torch.save({
            "state_dict": model.state_dict(),
            "input_dim": input_dim,
            "num_classes": len(INTENT_LABELS),
            "backend": "pytorch",
        }, os.path.join(ARTIFACT_DIR, "mlp.pt"))
    else:
        joblib.dump({
            "model": model,
            "input_dim": input_dim,
            "num_classes": len(INTENT_LABELS),
            "backend": "sklearn",
        }, os.path.join(ARTIFACT_DIR, "mlp.pt"))
    joblib.dump(vectorizer, os.path.join(ARTIFACT_DIR, "vectorizer.joblib"))
    with open(os.path.join(ARTIFACT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Save confusion matrix figure (best-effort; skip if matplotlib missing)
    try:
        import matplotlib.pyplot as plt
        # Square-ish, compact figure that renders cleanly at ~3 inches wide
        # in a two-column IEEE layout. Long intent labels get word-wrapped
        # across two lines so they don't overflow the page edge.
        wrapped = [lbl.replace(" ", "\n") for lbl in INTENT_LABELS]
        fig, ax = plt.subplots(figsize=(5.6, 5.0))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(INTENT_LABELS)))
        ax.set_yticks(range(len(INTENT_LABELS)))
        ax.set_xticklabels(wrapped, fontsize=8)
        ax.set_yticklabels(wrapped, fontsize=8)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("True", fontsize=9)
        ax.set_title("MLP Intent Classifier — Confusion Matrix",
                     fontsize=10)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(os.path.join(ARTIFACT_DIR, "confusion_matrix.png"),
                    dpi=200, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print(f"[model] (matplotlib plot skipped: {exc})")

    print(f"\n[model] Artifacts saved to: {ARTIFACT_DIR}")
    return metrics


# ---------------------------------------------------------------------------
# Inference utility (re-used by aggregator.py)
# ---------------------------------------------------------------------------
class IntentClassifier:
    """Loads the trained vectorizer + MLP and classifies free-text queries.
    Supports both PyTorch and scikit-learn backends transparently."""

    def __init__(self, artifact_dir: str = ARTIFACT_DIR):
        vec_path = os.path.join(artifact_dir, "vectorizer.joblib")
        mdl_path = os.path.join(artifact_dir, "mlp.pt")
        if not (os.path.exists(vec_path) and os.path.exists(mdl_path)):
            raise FileNotFoundError(
                "Model artifacts not found. Run `python model.py` first."
            )
        self.vectorizer = joblib.load(vec_path)

        # Sniff the saved format. Torch checkpoints start with PK\x03\x04
        # (zip header); joblib pickles do not — but easier to just try one,
        # fall back to the other.
        self._backend = None
        if _HAS_TORCH:
            try:
                bundle = torch.load(mdl_path, map_location=DEVICE, weights_only=False)
                if isinstance(bundle, dict) and "state_dict" in bundle:
                    self.model = IntentMLP(
                        input_dim=bundle["input_dim"],
                        num_classes=bundle["num_classes"],
                    ).to(DEVICE)
                    self.model.load_state_dict(bundle["state_dict"])
                    self.model.eval()
                    self._backend = "pytorch"
            except Exception:
                self._backend = None

        if self._backend is None:
            bundle = joblib.load(mdl_path)
            self.model = bundle["model"]
            self._backend = "sklearn"

    def predict(self, text: str) -> Tuple[str, float, np.ndarray]:
        x = self.vectorizer.transform([text]).toarray().astype(np.float32)
        if self._backend == "pytorch":
            with torch.no_grad():
                logits = self.model(torch.tensor(x, device=DEVICE))
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        else:
            probs = self.model.predict_proba(x)[0]
        idx = int(np.argmax(probs))
        return INTENT_LABELS[idx], float(probs[idx]), probs


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PULSE intent MLP.")
    parser.add_argument("--csv", default=None,
                        help="Optional path to a labeled CSV. "
                             "If absent, synthetic data is used.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    cfg = TrainConfig(max_epochs=args.epochs, batch_size=args.batch_size)
    train_and_evaluate(args.csv, cfg=cfg)
