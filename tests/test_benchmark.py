"""End-to-end smoke test: the benchmark harness runs without error on a tiny
config, for all four aggregation strategies, using a small synthetic dataset
(so this test doesn't depend on network access or a CIFAR-10 download)."""

import torch
from torch.utils.data import Subset

from data.fetch_data import SyntheticImageDataset, get_labels
from src.model import SmallCNN
from src.partition import dirichlet_partition
from src.fl_server import run_federated_training


def _tiny_setup(num_clients=3, alpha=0.5, seed=0):
    train_ds = SyntheticImageDataset(num_samples=120, num_classes=10, seed=seed)
    test_ds = SyntheticImageDataset(num_samples=40, num_classes=10, seed=seed + 1)
    labels = get_labels(train_ds)
    parts = dirichlet_partition(labels, num_clients=num_clients, alpha=alpha, seed=seed, min_samples_per_client=5)
    client_datasets = {cid: Subset(train_ds, idxs) for cid, idxs in parts.items()}
    return client_datasets, test_ds


def model_fn():
    return SmallCNN(num_classes=10)


def test_benchmark_runs_without_error_for_all_strategies():
    client_datasets, test_ds = _tiny_setup()

    for strategy in ["fedavg", "fedprox", "scaffold", "aema"]:
        history = run_federated_training(
            strategy=strategy,
            model_fn=model_fn,
            client_datasets=client_datasets,
            test_dataset=test_ds,
            num_rounds=2,
            local_epochs=1,
            lr=0.05,
            batch_size=8,
            device=torch.device("cpu"),
            seed=0,
        )
        assert len(history) == 2
        for record in history:
            assert "test_accuracy" in record
            assert "test_loss" in record
            assert 0.0 <= record["test_accuracy"] <= 1.0
            assert record["test_loss"] == record["test_loss"]  # not NaN

        if strategy == "aema":
            assert "aema_beta" in history[0]
            assert "aema_heterogeneity" in history[0]
            assert 0.0 <= history[0]["aema_beta"] <= 1.0


def test_benchmark_history_round_numbers_are_sequential():
    client_datasets, test_ds = _tiny_setup()
    history = run_federated_training(
        strategy="fedavg", model_fn=model_fn, client_datasets=client_datasets,
        test_dataset=test_ds, num_rounds=3, local_epochs=1, lr=0.05,
        batch_size=8, device=torch.device("cpu"), seed=0,
    )
    assert [r["round"] for r in history] == [1, 2, 3]
