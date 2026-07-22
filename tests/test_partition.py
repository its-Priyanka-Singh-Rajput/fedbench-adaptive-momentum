"""Tests for src/partition.py -- Dirichlet non-IID partitioning."""

import numpy as np

from src.partition import dirichlet_partition, label_distribution, non_iid_score


def _synthetic_labels(n=6000, num_classes=10, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, num_classes, size=n)


def test_partition_covers_all_samples_exactly_once():
    labels = _synthetic_labels()
    parts = dirichlet_partition(labels, num_clients=10, alpha=0.3, seed=1)
    all_idx = sorted([i for idxs in parts.values() for i in idxs])
    assert all_idx == list(range(len(labels)))


def test_partition_returns_requested_number_of_clients():
    labels = _synthetic_labels()
    parts = dirichlet_partition(labels, num_clients=7, alpha=0.5, seed=2)
    assert len(parts) == 7
    assert all(len(v) > 0 for v in parts.values())


def test_low_alpha_is_more_non_iid_than_high_alpha():
    """This is the core non-IID-ness check: a small Dirichlet alpha (e.g. 0.05)
    should produce a MORE skewed per-client label distribution (lower
    non_iid_score, since our score is 0=non-IID .. 1=IID) than a large alpha
    (e.g. 50, which approaches a uniform/IID split)."""
    labels = _synthetic_labels(n=8000, num_classes=10, seed=3)
    num_classes = 10

    parts_low_alpha = dirichlet_partition(labels, num_clients=10, alpha=0.05, seed=10)
    parts_high_alpha = dirichlet_partition(labels, num_clients=10, alpha=50.0, seed=10)

    counts_low = label_distribution(labels, parts_low_alpha, num_classes)
    counts_high = label_distribution(labels, parts_high_alpha, num_classes)

    score_low = non_iid_score(counts_low)
    score_high = non_iid_score(counts_high)

    assert score_low < score_high, (
        f"expected low-alpha partition to be more non-IID (lower score) than "
        f"high-alpha partition, got score_low={score_low:.4f} score_high={score_high:.4f}"
    )
    # High alpha should be close to fully IID (score near 1).
    assert score_high > 0.9


def test_non_iid_score_is_near_zero_for_single_class_clients():
    # Construct a maximally non-IID scenario by hand: each client only ever
    # sees ONE class.
    num_clients = 5
    num_classes = 5
    counts = np.eye(num_clients, num_classes, dtype=int) * 100
    score = non_iid_score(counts)
    assert score < 1e-6


def test_non_iid_score_is_one_for_uniform_clients():
    num_clients = 4
    num_classes = 4
    counts = np.full((num_clients, num_classes), 25, dtype=int)
    score = non_iid_score(counts)
    assert abs(score - 1.0) < 1e-6


def test_min_samples_per_client_respected():
    labels = _synthetic_labels(n=2000, num_classes=10, seed=5)
    parts = dirichlet_partition(labels, num_clients=10, alpha=0.3, seed=6, min_samples_per_client=5)
    assert all(len(v) >= 5 for v in parts.values())
