"""
fp_common.py — دوال مشتركة لتجارب FiberPulse (لا تحتاج TensorFlow)
Shared helpers: data loading, features, CV splits, metrics, permutation importance.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

CRITICAL_DBM = -28.0
MONTH_COLS = [f"month_{i}" for i in range(1, 9)]
FEATURE_NAMES = ["rx_dbm", "delta_rx", "margin_to_-28dBm",
                 "rolling_mean_3m", "cusum"]


# ───────────────────────── data ─────────────────────────
def load_csv(path):
    """Read the operator CSV and validate it. Returns a clean DataFrame."""
    df = pd.read_csv(path, sep=None, engine="python")  # auto-detects , or ;
    df.columns = [c.strip().lower() for c in df.columns]
    required = ["subscriber_id"] + MONTH_COLS + ["actual_failure"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    for c in MONTH_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    before = len(df)
    df = df.dropna(subset=MONTH_COLS).copy()
    df["actual_failure"] = (df["actual_failure"].astype(str).str.strip()
                            .str.lower().map({"1": 1, "true": 1, "0": 0,
                                              "false": 0}))
    df = df.dropna(subset=["actual_failure"]).copy()
    df["actual_failure"] = df["actual_failure"].astype(int)
    if len(df) < before:
        print(f"  (dropped {before - len(df)} invalid rows)")
    return df.reset_index(drop=True)


def make_features(rx):
    """rx: (N, K) in dBm  ->  (N, K, 5) features.

    0 rx_dbm            level
    1 delta_rx          month-to-month change
    2 margin            distance above the -28 dBm threshold
    3 rolling_mean_3m   trailing mean over 3 months
    4 cusum             one-sided CUSUM, baseline = mean of first 3 months
    """
    rx = np.asarray(rx, dtype=np.float32)
    n, k = rx.shape
    delta = np.zeros_like(rx)
    delta[:, 1:] = rx[:, 1:] - rx[:, :-1]
    margin = rx - CRITICAL_DBM
    roll = np.stack([rx[:, max(0, t - 2):t + 1].mean(axis=1)
                     for t in range(k)], axis=1)
    base = rx[:, :3].mean(axis=1)
    cusum = np.zeros_like(rx)
    for t in range(1, k):
        cusum[:, t] = np.maximum(0.0, cusum[:, t - 1] + (base - rx[:, t] - 0.15))
    return np.stack([rx, delta, margin, roll, cusum], axis=-1)


def summary_features(rx):
    """Flat per-subscriber features for classical models. rx: (N, K)."""
    rx = np.asarray(rx, dtype=np.float64)
    n, k = rx.shape
    t = np.arange(k) - (k - 1) / 2.0
    slope = ((rx - rx.mean(axis=1, keepdims=True)) * t).sum(axis=1) / (t ** 2).sum()
    d = np.diff(rx, axis=1)
    f = np.stack([rx[:, -1], slope, d.mean(axis=1), d.min(axis=1),
                  rx[:, -1] - rx[:, 0], rx[:, -1] - CRITICAL_DBM,
                  rx[:, -3:].mean(axis=1)], axis=1)
    names = ["last_rx", "slope", "mean_delta", "max_drop", "total_change",
             "margin", "mean_last3"]
    return f, names


class Standardizer:
    """Per-feature standardisation fitted on training data only."""

    def fit(self, x):
        flat = x.reshape(-1, x.shape[-1])
        self.mean = flat.mean(axis=0)
        self.std = flat.std(axis=0) + 1e-8
        return self

    def transform(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


# ───────────────────────── CV ─────────────────────────
def cv_splits(y, groups=None, n_splits=5, seed=42):
    """Stratified K-fold; if groups is given, whole PON groups stay together."""
    y = np.asarray(y)
    if groups is not None:
        kf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                  random_state=seed)
        return list(kf.split(np.zeros(len(y)), y, groups))
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(kf.split(np.zeros(len(y)), y))


# ───────────────────────── metrics ─────────────────────────
def best_f1_threshold(y, score):
    """Threshold maximising F1 on the given (training) data."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    best_t, best_f = float(np.median(score)), -1.0
    for thr in np.unique(np.quantile(score, np.linspace(0.5, 0.999, 200))):
        pred = score >= thr
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f:
            best_f, best_t = f1, float(thr)
    return best_t


def metrics(y, score, pred=None, thr=0.5):
    """Threshold-free (AUC, PR-AUC) + thresholded metrics."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    if pred is None:
        pred = score >= thr
    pred = np.asarray(pred).astype(bool)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    two_class = len(np.unique(y)) == 2
    return {
        "auc": float(roc_auc_score(y, score)) if two_class else float("nan"),
        "pr_auc": float(average_precision_score(y, score)) if two_class else float("nan"),
        "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "mcc": float(matthews_corrcoef(y, pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def summarize(fold_metrics):
    """mean and std over folds for every numeric key."""
    out = {}
    for k in fold_metrics[0]:
        v = np.array([m[k] for m in fold_metrics], dtype=float)
        out[k] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))}
    return out


def print_row(name, summ):
    g = lambda k: f"{summ[k]['mean'] * 100:5.1f}±{summ[k]['std'] * 100:4.1f}"
    print(f"{name:34s} AUC {g('auc')} | PR-AUC {g('pr_auc')} | "
          f"P {g('precision')} | R {g('recall')} | F1 {g('f1')} | "
          f"MCC {summ['mcc']['mean']:.3f}")


# ───────────────────── explainability ─────────────────────
def permutation_importance(predict_fn, x, y, n_repeats=3, seed=0):
    """AUC drop when one (month, feature) column is shuffled across subscribers.
    x: (N, T, F). Returns array (T, F). Out-of-sample if x is a held-out fold.
    """
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, predict_fn(x))
    n, t_len, f_len = x.shape
    imp = np.zeros((t_len, f_len))
    for t in range(t_len):
        for f in range(f_len):
            drops = []
            for _ in range(n_repeats):
                xp = x.copy()
                xp[:, t, f] = xp[rng.permutation(n), t, f]
                drops.append(base - roc_auc_score(y, predict_fn(xp)))
            imp[t, f] = np.mean(drops)
    return imp


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    print(f"  saved -> {path}")
