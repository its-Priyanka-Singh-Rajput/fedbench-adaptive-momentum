"""
benchmark.py
------------
Runs all four aggregation strategies (FedAvg, FedProx, SCAFFOLD, AEMA) under
identical conditions -- same client data partition, same model init seed,
same local-training hyperparameters, same number of rounds -- and logs
per-round test accuracy/loss for each to a results file that the Streamlit
app (app/streamlit_app.py) reads.

Usage:
    python -m src.benchmark                      # full-scale config (see below)
    python -m src.benchmark --tiny                # tiny config, for smoke tests
    python -m src.benchmark --rounds 20 --clients 10 --alpha 0.3
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import torch
from torch.utils.data import Subset

from data.fetch_data import (
    get_cifar10,
    get_labels,
    subset_dataset,
    DEFAULT_TRAIN_SUBSET_SIZE,
    SyntheticImageDataset,
)
from src.model import SmallCNN
from src.partition import dirichlet_partition, label_distribution, non_iid_score
from src.fl_server import run_federated_training

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
RESULTS_DIR = os.path.abspath(RESULTS_DIR)


def build_client_datasets(train_ds, num_clients: int, alpha: float, seed: int) -> Dict[int, Subset]:
    labels = get_labels(train_ds)
    parts = dirichlet_partition(labels, num_clients=num_clients, alpha=alpha, seed=seed)
    counts = label_distribution(labels, parts, num_classes=int(labels.max()) + 1)
    het_score = non_iid_score(counts)
    client_datasets = {cid: Subset(train_ds, idxs) for cid, idxs in parts.items()}
    return client_datasets, counts, het_score


def run_benchmark(
    num_clients: int = 10,
    alpha: float = 0.1,
    num_rounds: int = 20,
    local_epochs: int = 2,
    lr: float = 0.03,
    batch_size: int = 32,
    train_subset_size: int = DEFAULT_TRAIN_SUBSET_SIZE,
    seed: int = 42,
    strategies: List[str] = None,
    output_name: str = "benchmark_results.json",
    force_synthetic: bool = False,
) -> Dict:
    strategies = strategies or ["fedavg", "fedprox", "scaffold", "aema"]
    device = torch.device("cpu")

    print(f"[benchmark] Loading dataset...")
    if force_synthetic:
        print("[benchmark] --synthetic requested: skipping CIFAR-10 download, "
              "using SyntheticImageDataset directly.")
        full_train_ds = SyntheticImageDataset(num_samples=max(train_subset_size, 500), seed=seed)
        test_ds = SyntheticImageDataset(num_samples=2000, seed=seed + 1)
        used_real_cifar10 = False
    else:
        full_train_ds, test_ds, used_real_cifar10 = get_cifar10(download=True)
    train_ds = subset_dataset(full_train_ds, train_subset_size, seed=seed)
    print(f"[benchmark] Using real CIFAR-10: {used_real_cifar10}. "
          f"Train subset size: {len(train_ds)}, test size: {len(test_ds)}")

    print(f"[benchmark] Partitioning {len(train_ds)} samples across {num_clients} clients "
          f"(Dirichlet alpha={alpha})...")
    client_datasets, label_counts, het_score = build_client_datasets(train_ds, num_clients, alpha, seed)
    print(f"[benchmark] Non-IID score (0=fully non-IID, 1=IID): {het_score:.4f}")
    for cid in sorted(client_datasets.keys()):
        print(f"  client {cid}: n={len(client_datasets[cid])}, label_counts={label_counts[cid].tolist()}")

    def model_fn():
        return SmallCNN(num_classes=10)

    results = {
        "config": {
            "num_clients": num_clients,
            "alpha": alpha,
            "num_rounds": num_rounds,
            "local_epochs": local_epochs,
            "lr": lr,
            "batch_size": batch_size,
            "train_subset_size": len(train_ds),
            "test_size": len(test_ds),
            "seed": seed,
            "used_real_cifar10": used_real_cifar10,
            "non_iid_score": het_score,
            "strategies": strategies,
        },
        "client_label_counts": label_counts.tolist(),
        "history": {},
        "timing_seconds": {},
    }

    for strategy in strategies:
        print(f"\n[benchmark] === Running strategy: {strategy} ===")
        t0 = time.time()
        history = run_federated_training(
            strategy=strategy,
            model_fn=model_fn,
            client_datasets=client_datasets,
            test_dataset=test_ds,
            num_rounds=num_rounds,
            local_epochs=local_epochs,
            lr=lr,
            batch_size=batch_size,
            device=device,
            seed=seed,
        )
        elapsed = time.time() - t0
        results["history"][strategy] = history
        results["timing_seconds"][strategy] = elapsed
        final = history[-1]
        print(f"[benchmark] {strategy} done in {elapsed:.1f}s. "
              f"Final round {final['round']}: acc={final['test_accuracy']:.4f} "
              f"loss={final['test_loss']:.4f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, output_name)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[benchmark] Results written to {out_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="FedBench: run all 4 aggregators under identical conditions.")
    parser.add_argument("--tiny", action="store_true", help="Run a tiny fast config (for smoke tests).")
    parser.add_argument("--synthetic", action="store_true",
                         help="Force the synthetic fallback dataset, skipping any CIFAR-10 download attempt.")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-subset-size", type=int, default=DEFAULT_TRAIN_SUBSET_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-name", type=str, default="benchmark_results.json")
    args = parser.parse_args()

    if args.tiny:
        run_benchmark(
            num_clients=3, alpha=0.3, num_rounds=2, local_epochs=1, lr=0.05,
            batch_size=16, train_subset_size=300, seed=1,
            output_name="tiny_smoke_results.json",
            force_synthetic=args.synthetic,
        )
    else:
        run_benchmark(
            num_clients=args.clients, alpha=args.alpha, num_rounds=args.rounds,
            local_epochs=args.local_epochs, lr=args.lr, batch_size=args.batch_size,
            train_subset_size=args.train_subset_size, seed=args.seed,
            output_name=args.output_name,
            force_synthetic=args.synthetic,
        )


if __name__ == "__main__":
    main()
