"""
eval/metrics.py
===============
Cluster evaluation metrics (labels used ONLY here).

Functions
---------
cluster_purity(labels_true, labels_pred) -> float
    Fraction of segments in the majority true-label class of each cluster.

adjusted_rand_index(labels_true, labels_pred) -> float
    Wrapper around sklearn for convenience.

review_reduction(n_groups, n_segments) -> float
    1 – (n_groups / n_segments)

results_table(records) -> pd.DataFrame
    Aggregates per-method results into a comparison table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


def cluster_purity(labels_true: list | np.ndarray,
                   labels_pred: list | np.ndarray) -> float:
    """
    Cluster purity = (1/N) * sum_k max_j |c_k ∩ t_j|

    where c_k is the set of points in cluster k and t_j is the set of
    points in ground-truth class j.

    Parameters
    ----------
    labels_true : array-like of int/str, shape (n_samples,)
    labels_pred : array-like of int/str, shape (n_samples,)

    Returns
    -------
    float in [0, 1]
    """
    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)

    if len(labels_true) == 0:
        return 0.0

    total_correct = 0
    for cluster_id in np.unique(labels_pred):
        mask = labels_pred == cluster_id
        if mask.sum() == 0:
            continue
        # majority true label within this cluster
        unique, counts = np.unique(labels_true[mask], return_counts=True)
        total_correct += counts.max()

    return total_correct / len(labels_true)


def adjusted_rand_index(labels_true: list | np.ndarray,
                        labels_pred: list | np.ndarray) -> float:
    """Adjusted Rand Index via sklearn."""
    return float(adjusted_rand_score(labels_true, labels_pred))


def review_reduction(n_groups: int, n_segments: int) -> float:
    """1 – (n_groups / n_segments).  Returns 0 when n_segments == 0."""
    if n_segments == 0:
        return 0.0
    return 1.0 - n_groups / n_segments


def results_table(records: list[dict]) -> pd.DataFrame:
    """
    Build a human-readable results table from a list of evaluation records.

    Each record must contain:
        method, n_groups, purity, ari, review_reduction, split

    Returns a DataFrame sorted by split then purity descending.
    """
    df = pd.DataFrame(records)
    if df.empty:
        return df
    cols = ["method", "split", "n_groups", "purity", "ari", "review_reduction"]
    for c in cols:
        if c not in df.columns:
            df[c] = float("nan")
    return (
        df[cols]
        .sort_values(["split", "purity"], ascending=[True, False])
        .reset_index(drop=True)
    )
