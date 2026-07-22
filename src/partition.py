"""
partition.py
------------
Dirichlet-distribution label-skew partitioning of a classification dataset
across N simulated federated clients. This is the standard non-IID
partitioning scheme used in FL literature (e.g. Hsu et al. 2019,
"Measuring the Effects of Non-Identical Data Distribution for Federated
Visual Classification").

For each class c, we draw a proportion vector p_c ~ Dirichlet(alpha, ..., alpha)
over the N clients (one alpha-vector of length N per class). Samples of class c
are then split across clients according to p_c. A small alpha (e.g. 0.1) makes
p_c close to one-hot -> each client sees mostly one or two classes (severe
label skew / high heterogeneity). A large alpha (e.g. 100) makes p_c close to
uniform -> every client sees roughly the same class distribution (near-IID).

We use alpha = 0.1 by default in this benchmark ("very non-IID" in the
common FL-benchmark convention of alpha in {0.1, 0.5}): most clients end up
dominated by 1-3 classes rather than seeing a roughly uniform label mix.
This is the harder, more realistic regime for cross-silo FL (e.g. hospitals,
where one site may see mostly one condition) and is the setting where naive
FedAvg is expected to struggle the most -- i.e. where an adaptive aggregator
has the most room to help.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def dirichlet_partition(
    labels: Sequence[int],
    num_clients: int,
    alpha: float,
    seed: int = 42,
    min_samples_per_client: int = 10,
) -> Dict[int, List[int]]:
    """Partition dataset indices across clients using a Dirichlet label-skew split.

    Args:
        labels: sequence of integer class labels for the full dataset (index-aligned).
        num_clients: number of simulated FL clients (N).
        alpha: Dirichlet concentration parameter. Smaller => more non-IID.
        seed: RNG seed for reproducibility.
        min_samples_per_client: if any client ends up with fewer samples than
            this after partitioning, the partition is retried with a new draw
            (up to a small number of attempts) to avoid degenerate empty clients.

    Returns:
        Dict mapping client_id -> list of dataset indices assigned to that client.
    """
    labels = np.asarray(labels)
    num_classes = int(labels.max()) + 1
    rng = np.random.default_rng(seed)

    for attempt in range(20):
        client_indices: Dict[int, List[int]] = {i: [] for i in range(num_clients)}

        for c in range(num_classes):
            class_idx = np.where(labels == c)[0]
            rng.shuffle(class_idx)

            # Draw the per-client proportion vector for this class.
            proportions = rng.dirichlet(alpha=np.repeat(alpha, num_clients))
            # Convert proportions to cumulative split points over the class's samples.
            split_points = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]
            class_splits = np.split(class_idx, split_points)

            for client_id, idx_chunk in enumerate(class_splits):
                client_indices[client_id].extend(idx_chunk.tolist())

        sizes = [len(v) for v in client_indices.values()]
        if min(sizes) >= min_samples_per_client:
            break
        seed += 1
        rng = np.random.default_rng(seed)
    else:
        raise RuntimeError(
            "Could not produce a Dirichlet partition with all clients above "
            f"min_samples_per_client={min_samples_per_client} after 20 attempts. "
            "Try a larger alpha or a smaller num_clients."
        )

    # Shuffle within each client so class-ordering doesn't leak into local batches.
    for client_id in client_indices:
        rng.shuffle(client_indices[client_id])

    return client_indices


def label_distribution(
    labels: Sequence[int], client_indices: Dict[int, List[int]], num_classes: int
) -> np.ndarray:
    """Return a (num_clients, num_classes) count matrix of labels per client."""
    labels = np.asarray(labels)
    num_clients = len(client_indices)
    counts = np.zeros((num_clients, num_classes), dtype=int)
    for client_id, idxs in client_indices.items():
        client_labels = labels[idxs]
        for c in range(num_classes):
            counts[client_id, c] = int(np.sum(client_labels == c))
    return counts


def non_iid_score(counts: np.ndarray) -> float:
    """A simple scalar heterogeneity score: mean per-client label-distribution
    entropy, normalized so that 0 = fully non-IID (one class per client) and
    1 = perfectly IID (uniform label distribution per client). Lower is more
    non-IID.
    """
    num_classes = counts.shape[1]
    probs = counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None)
    # Avoid log(0)
    entropies = -np.sum(np.where(probs > 0, probs * np.log(probs + 1e-12), 0.0), axis=1)
    max_entropy = np.log(num_classes)
    return float(np.mean(entropies) / max_entropy)


if __name__ == "__main__":
    # Quick smoke test with synthetic labels.
    rng = np.random.default_rng(0)
    fake_labels = rng.integers(0, 10, size=5000)
    parts = dirichlet_partition(fake_labels, num_clients=10, alpha=0.3, seed=1)
    counts = label_distribution(fake_labels, parts, num_classes=10)
    print("Client sizes:", [len(v) for v in parts.values()])
    print("Non-IID score (0=non-IID, 1=IID):", non_iid_score(counts))
