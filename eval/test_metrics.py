# -*- coding: utf-8 -*-
"""
eval/test_metrics.py
====================
Unit tests for cluster_purity and adjusted_rand_index.

Run with:
    python -m pytest eval/test_metrics.py -v
or:
    python eval/test_metrics.py
"""

import sys
import pathlib
import numpy as np

# Allow running from project root
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from eval.metrics import cluster_purity, adjusted_rand_index, review_reduction


# ─────────────────────────────────────────────────────────────────────────────
# cluster_purity tests
# ─────────────────────────────────────────────────────────────────────────────

def test_purity_perfect():
    """Perfect clustering → purity = 1.0."""
    true = [0, 0, 1, 1, 2, 2]
    pred = [0, 0, 1, 1, 2, 2]
    assert cluster_purity(true, pred) == 1.0, "Perfect clustering must yield 1.0"


def test_purity_single_cluster():
    """All in one cluster, 3 labels → purity = 4/6."""
    true = [0, 0, 0, 0, 1, 2]
    pred = [0, 0, 0, 0, 0, 0]
    expected = 4 / 6
    result = cluster_purity(true, pred)
    assert abs(result - expected) < 1e-9, f"Expected {expected}, got {result}"


def test_purity_random_worst():
    """Uniformly random clusters on 2 classes, worst case ≈ 0.5."""
    true = [0, 1, 0, 1]
    pred = [0, 0, 1, 1]
    # cluster 0: {0,1} → majority=1, cluster 1: {0,1} → majority=1
    expected = 2 / 4
    result = cluster_purity(true, pred)
    assert abs(result - expected) < 1e-9, f"Expected {expected}, got {result}"


def test_purity_empty():
    """Empty arrays → purity = 0.0."""
    assert cluster_purity([], []) == 0.0


def test_purity_known_example():
    """
    Example from Manning et al. Introduction to Information Retrieval:
    Three clusters with mixed labels.
    Cluster 1: [x, x, x, o, o]   majority x=3  → 3 correct
    Cluster 2: [x, x, o, o, o]   majority o=3  → 3 correct
    Cluster 3: [x, x, x, x, o]   majority x=4  → 4 correct
    N=15, purity = 10/15
    """
    # Encode: x=0, o=1, diamond=2
    true = [0, 0, 0, 1, 1,    # cluster 1
            0, 0, 1, 1, 1,    # cluster 2
            0, 0, 0, 0, 1]    # cluster 3
    pred = [0, 0, 0, 0, 0,
            1, 1, 1, 1, 1,
            2, 2, 2, 2, 2]
    result = cluster_purity(true, pred)
    expected = 10 / 15
    assert abs(result - expected) < 1e-9, f"Expected {expected:.4f}, got {result:.4f}"


# ─────────────────────────────────────────────────────────────────────────────
# adjusted_rand_index tests
# ─────────────────────────────────────────────────────────────────────────────

def test_ari_perfect():
    """Perfect clustering → ARI = 1.0."""
    true = [0, 0, 1, 1]
    pred = [0, 0, 1, 1]
    assert abs(adjusted_rand_index(true, pred) - 1.0) < 1e-9


def test_ari_random():
    """ARI of random-label assignment should be near 0 (can be negative)."""
    rng = np.random.default_rng(42)
    n = 200
    true = rng.integers(0, 5, n)
    pred = rng.integers(0, 5, n)
    ari = adjusted_rand_index(true, pred)
    assert -1.0 <= ari <= 1.0, f"ARI out of range: {ari}"
    assert abs(ari) < 0.2, f"Random ARI should be near 0, got {ari:.3f}"


def test_ari_negative_possible():
    """ARI can be negative for adversarial clustering."""
    # All same cluster vs all in separate clusters
    true = [0, 0, 1, 1]
    pred = [0, 1, 0, 1]   # worst anti-correlated partition
    ari = adjusted_rand_index(true, pred)
    assert ari <= 0.0, f"Anti-correlated clustering should have ARI ≤ 0, got {ari}"


# ─────────────────────────────────────────────────────────────────────────────
# review_reduction tests
# ─────────────────────────────────────────────────────────────────────────────

def test_review_reduction_basic():
    assert abs(review_reduction(10, 100) - 0.90) < 1e-9


def test_review_reduction_zero_segs():
    assert review_reduction(0, 0) == 0.0


def test_review_reduction_no_reduction():
    assert review_reduction(100, 100) == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_purity_perfect,
        test_purity_single_cluster,
        test_purity_random_worst,
        test_purity_empty,
        test_purity_known_example,
        test_ari_perfect,
        test_ari_random,
        test_ari_negative_possible,
        test_review_reduction_basic,
        test_review_reduction_zero_segs,
        test_review_reduction_no_reduction,
    ]
    # Reconfigure stdout to UTF-8 on Windows to handle Unicode symbols
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR {t.__name__}: {type(e).__name__} - {e}")
            failed += 1

    print(f"\n{passed}/{passed + failed} tests passed.")
    sys.stdout.flush()
    sys.exit(0 if failed == 0 else 1)
