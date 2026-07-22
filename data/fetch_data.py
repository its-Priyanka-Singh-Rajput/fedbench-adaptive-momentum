"""
data/fetch_data.py
-------------------
Dataset fetch + subsetting utilities for the FedBench benchmark.

Primary path: CIFAR-10 via torchvision (auto-downloads ~170MB to
`data/raw/` on first use). To keep the *whole benchmark* (4 aggregators x
several rounds x several clients, all on CPU) fast, we do NOT use the full
50,000-image training set. Instead we draw a fixed-size random subset (see
`DEFAULT_TRAIN_SUBSET_SIZE`) once per benchmark run, then Dirichlet-partition
that subset across simulated clients (src/partition.py). The full 10,000-image
CIFAR-10 test set is used as-is for evaluation (it's cheap to run inference
on).

Fallback path: if CIFAR-10 cannot be downloaded (no network in the sandbox),
we fall back to a synthetic CIFAR-shaped dataset (`SyntheticImageDataset`)
with the same tensor shapes (3x32x32, 10 classes) so the rest of the pipeline
is unaffected. This is clearly logged and must be reflected honestly in
README/PAPER results if it is ever triggered.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
DEFAULT_TRAIN_SUBSET_SIZE = 8000  # out of 50,000 -- see README "At production scale"
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


class SyntheticImageDataset(Dataset):
    """CIFAR-shaped synthetic fallback dataset (used ONLY if CIFAR-10 download fails).

    Generates class-conditional Gaussian-blob images so that a small CNN can
    still learn *something* above chance, which keeps the benchmark
    meaningful as a pipeline test even without real data. This is NOT a
    substitute for real results and is always labeled as such in outputs.
    """

    def __init__(self, num_samples: int, num_classes: int = 10, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.num_classes = num_classes
        self.labels = rng.integers(0, num_classes, size=num_samples)
        # Each class gets a fixed random "mean image"; samples are that mean + noise.
        class_means = rng.normal(0, 1, size=(num_classes, 3, 32, 32)).astype(np.float32)
        noise = rng.normal(0, 0.6, size=(num_samples, 3, 32, 32)).astype(np.float32)
        self.images = class_means[self.labels] + noise

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.from_numpy(self.images[idx]), int(self.labels[idx])


def get_cifar10(download: bool = True) -> Tuple[Dataset, Dataset, bool]:
    """Return (train_dataset, test_dataset, used_real_cifar10: bool).

    Tries real CIFAR-10 first; falls back to SyntheticImageDataset on any
    download/IO failure so the pipeline still runs end to end.
    """
    try:
        import torchvision
        import torchvision.transforms as T

        transform = T.Compose([
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train_ds = torchvision.datasets.CIFAR10(
            root=DATA_ROOT, train=True, download=download, transform=transform
        )
        test_ds = torchvision.datasets.CIFAR10(
            root=DATA_ROOT, train=False, download=download, transform=transform
        )
        return train_ds, test_ds, True
    except Exception as e:  # pragma: no cover - network-dependent fallback path
        print(f"[fetch_data] CIFAR-10 download/load failed ({e!r}); "
              f"falling back to SyntheticImageDataset. Results using this "
              f"fallback are NOT real CIFAR-10 numbers -- see README.")
        train_ds = SyntheticImageDataset(num_samples=DEFAULT_TRAIN_SUBSET_SIZE, seed=0)
        test_ds = SyntheticImageDataset(num_samples=2000, seed=1)
        return train_ds, test_ds, False


def get_labels(dataset: Dataset) -> np.ndarray:
    """Extract integer labels for an entire dataset as a numpy array."""
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets)
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels)
    # Fallback: iterate (slow, but robust).
    return np.asarray([dataset[i][1] for i in range(len(dataset))])


def subset_dataset(dataset: Dataset, subset_size: int, seed: int = 0) -> Subset:
    """Return a fixed-size random subset of `dataset` (without replacement)."""
    rng = np.random.default_rng(seed)
    n = len(dataset)
    subset_size = min(subset_size, n)
    idx = rng.choice(n, size=subset_size, replace=False)
    return Subset(dataset, idx.tolist())


if __name__ == "__main__":
    train_ds, test_ds, used_real = get_cifar10(download=True)
    print(f"Used real CIFAR-10: {used_real}")
    print(f"Full train size: {len(train_ds)}, test size: {len(test_ds)}")
    sub = subset_dataset(train_ds, DEFAULT_TRAIN_SUBSET_SIZE, seed=0)
    print(f"Benchmark train subset size: {len(sub)}")
