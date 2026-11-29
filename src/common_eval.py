"""Shared evaluation utilities for all models (Logistic Regression, BERTurk, ...).

Using the same functions for every model guarantees identical metrics,
identical prediction-file formats and identical sample IDs.
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

LABELS = ["Negative", "Positive"]
DOMAINS = ["Movie Reviews", "Product Reviews", "Hotel Reviews", "Tweets"]


def slug(name):
    return name.lower().replace(" ", "_")


# ---------------------------------------------------------------- sample IDs
def sample_id(text):
    """Stable ID of a review: first 16 hex characters of the MD5 hash of its exact text."""
    return hashlib.md5(str(text).encode("utf-8")).hexdigest()[:16]


def add_sample_ids(df):
    df = df.copy()
    df["sample_id"] = df["text"].map(sample_id)
    assert df["sample_id"].is_unique, "sample_id collision or duplicate texts"
    return df


# ----------------------------------------------------- dataset versioning
def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def dataset_fingerprint(paths):
    """File name, size, number of rows and MD5 hash of every dataset file used in an experiment."""
    out = {}
    for key, path in paths.items():
        if path is None or not os.path.exists(path):
            continue
        out[key] = {"file": os.path.basename(path), "bytes": os.path.getsize(path),
                    "rows": len(pd.read_csv(path, usecols=["text"])),
                    "md5": file_md5(path)}
    return out


# ------------------------------------------------------------------ metrics
def evaluate(y_true, y_pred):
    """All metrics requested by the advisor for one model on one test set."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=LABELS).ravel()
    n = len(y_true)
    return {
        "n_test": n,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": mp, "macro_recall": mr, "macro_f1": mf1,
        "neg_precision": p[0], "neg_recall": r[0], "neg_f1": f1[0], "neg_support": int(support[0]),
        "pos_precision": p[1], "pos_recall": r[1], "pos_f1": f1[1], "pos_support": int(support[1]),
        "pct_pred_negative": float(np.mean(y_pred == "Negative")),
        "pct_pred_positive": float(np.mean(y_pred == "Positive")),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def prediction_frame(test_df, y_pred, prob_positive):
    """Per-sample predictions: stable ID, text, true label, predicted label and class probabilities."""
    prob_positive = np.asarray(prob_positive, dtype=float)
    return pd.DataFrame({
        "sample_id": test_df["text"].map(sample_id).values,
        "domain": test_df["Domain"].values,
        "text": test_df["text"].values,
        "label": test_df["label"].values,
        "pred": np.asarray(y_pred),
        "prob_negative": 1.0 - prob_positive,
        "prob_positive": prob_positive,
    })


# ---------------------------------------------------------- transfer loss
def transfer_loss(f1_matrix, target_in_domain=None):
    """Transfer Loss = target in-domain Macro-F1 - cross-domain Macro-F1 (positive = performance drop).

    f1_matrix: DataFrame (rows = source, columns = target) of Macro-F1 scores.
    target_in_domain: optional Series with the in-domain Macro-F1 of each target domain;
                      by default the diagonal of f1_matrix is used.
    """
    if target_in_domain is None:
        target_in_domain = pd.Series({d: f1_matrix.loc[d, d] for d in f1_matrix.columns if d in f1_matrix.index})
    return target_in_domain.reindex(f1_matrix.columns) - f1_matrix


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
