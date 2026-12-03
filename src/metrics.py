"""Metrik bersama. Pakai evaluate() supaya nama kunci seragam di semua skenario."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score


def ece(y, probs, bins=15):
    """Expected calibration error: selisih rata-rata confidence vs akurasi per bin."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def evaluate(y, probs, prefix):
    """-> {'<prefix>_acc', '<prefix>_macro_f1', '<prefix>_macro_prec', '<prefix>_bal_acc', '<prefix>_ece'}; prefix 'val' atau 'test'."""
    pred = probs.argmax(1)
    return {f"{prefix}_acc": float(accuracy_score(y, pred)),
            f"{prefix}_macro_f1": float(f1_score(y, pred, average="macro")),
            f"{prefix}_macro_prec": float(precision_score(y, pred, average="macro", zero_division=0)),
            f"{prefix}_bal_acc": float(balanced_accuracy_score(y, pred)),
            f"{prefix}_ece": ece(np.asarray(y), np.asarray(probs))}
