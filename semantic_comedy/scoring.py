"""Precision, recall, F1, the 95% range of F1, and paired tests for comparing two systems."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest, bootstrap
from sklearn.metrics import f1_score, precision_recall_fscore_support

from semantic_comedy.config import SEED

# One True/False value per joke: gold labels or a system's flags.
Labels = pd.Series | np.ndarray


def score(gold: Labels, pred: Labels) -> dict[str, float]:
    """Return {"precision": ..., "recall": ..., "F1": ...} for parallel gold and pred labels."""
    precision, recall, f1_value, _ = precision_recall_fscore_support(gold, pred, average="binary", zero_division=0)
    return {"precision": float(precision), "recall": float(recall), "F1": float(f1_value)}


def f1(gold: Labels, pred: Labels) -> float:
    """Return the F1 of pred against gold."""
    return float(f1_score(gold, pred, zero_division=0))


def bootstrap_ci(gold: Labels, pred: Labels) -> tuple[float, float]:
    """Return the (low, high) 95% range of F1 over 1,000 resamples of the jokes."""
    data = (np.asarray(gold), np.asarray(pred))
    result = bootstrap(data, f1, paired=True, vectorized=False, n_resamples=1000, method="percentile", rng=SEED)
    return float(result.confidence_interval.low), float(result.confidence_interval.high)


def f1_rows(gold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Return the F1 of each row: gold and pred are (resamples x jokes) True/False arrays."""
    tp = (gold & pred).sum(1)
    return 2 * tp / np.maximum(gold.sum(1) + pred.sum(1), 1)


def paired_f1_change(gold: Labels, before: Labels, after: Labels, resamples: int = 5000) -> dict[str, float]:
    """Return the F1 change (after - before), its 95% range, and the share of resamples where it is 0 or less.
    Both systems are scored on the same resampled jokes each time (a paired bootstrap)."""
    gold, before, after = (np.asarray(x, dtype=bool) for x in (gold, before, after))
    rng = np.random.default_rng(SEED)
    changes = []
    for start in range(0, resamples, 500):   # 500 resamples at a time keeps memory small
        rows = rng.integers(0, len(gold), (min(500, resamples - start), len(gold)))
        changes.append(f1_rows(gold[rows], after[rows]) - f1_rows(gold[rows], before[rows]))
    changes = np.concatenate(changes)
    low, high = np.percentile(changes, [2.5, 97.5])
    return {"change": f1(gold, after) - f1(gold, before), "change low": float(low), "change high": float(high),
            "P(change <= 0)": float(np.mean(changes <= 0))}


def mcnemar(gold: Labels, before: Labels, after: Labels) -> dict[str, float]:
    """Return McNemar's exact test: of the jokes only one system gets right, does either win more than chance?"""
    gold, before, after = (np.asarray(x, dtype=bool) for x in (gold, before, after))
    fixed = int(((before != gold) & (after == gold)).sum())
    broken = int(((before == gold) & (after != gold)).sum())
    p = binomtest(fixed, fixed + broken).pvalue if fixed + broken else 1.0
    return {"jokes fixed": fixed, "jokes newly wrong": broken, "p-value": float(p)}
