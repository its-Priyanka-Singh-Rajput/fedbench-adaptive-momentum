"""
fl_server.py
------------
Server-side orchestration: runs one federated aggregation strategy end to
end over a fixed number of communication rounds, given a fixed client
partition. Handles client selection (all clients participate each round --
"full participation", the common small-scale FL benchmark setting), calling
`fl_client.local_train` per client, dispatching to the right aggregator in
`aggregators.py`, and evaluating the resulting global model on a held-out
test set each round.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from src import aggregators
from src.fl_client import local_train


def evaluate(model: nn.Module, state: Dict[str, torch.Tensor], test_dataset: Dataset, device: torch.device, batch_size: int = 256) -> Dict[str, float]:
    """Evaluate a given global model state on a test dataset. Returns loss and accuracy."""
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss(reduction="sum")
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            total_loss += float(loss.item())
            pred = out.argmax(dim=1)
            correct += int((pred == yb).sum().item())
            total += yb.size(0)

    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}


def run_federated_training(
    strategy: str,
    model_fn,
    client_datasets: Dict[int, Subset],
    test_dataset: Dataset,
    num_rounds: int,
    local_epochs: int,
    lr: float,
    batch_size: int,
    device: torch.device,
    seed: int = 0,
    prox_mu: float = 0.1,
    aema_beta_min: float = 0.1,
    aema_beta_max: float = 0.9,
    aema_sensitivity: float = 8.0,
) -> List[Dict[str, float]]:
    """Run `num_rounds` of federated training under one aggregation strategy.

    Args:
        strategy: one of 'fedavg', 'fedprox', 'scaffold', 'aema'.
        model_fn: zero-arg callable returning a fresh model instance
            (architecture must match across calls; used both as the
            "working" model reused for local training and eval).
        client_datasets: dict client_id -> Subset (this client's local data).
        test_dataset: shared held-out test set for evaluating the global model.
        num_rounds: number of communication rounds (T).
        local_epochs: local epochs per client per round (E).
        lr: local SGD learning rate.
        batch_size: local minibatch size.
        device: torch device.
        seed: base RNG seed (per-round/per-client seeds derived from this for
            reproducibility and identical conditions across strategies).
        prox_mu: FedProx proximal coefficient (only used if strategy=='fedprox').
        aema_beta_min/beta_max/sensitivity: AEMA hyperparameters (only used if
            strategy=='aema').

    Returns:
        List of per-round result dicts: {"round": t, "loss": ..., "accuracy": ...,
        plus strategy-specific extras (e.g. "aema_beta", "aema_heterogeneity")}.
    """
    assert strategy in {"fedavg", "fedprox", "scaffold", "aema"}, f"unknown strategy {strategy}"

    torch.manual_seed(seed)
    global_model = model_fn()
    global_state = OrderedDict((k, v.clone()) for k, v in global_model.state_dict().items())

    client_ids = sorted(client_datasets.keys())
    num_clients_total = len(client_ids)

    # SCAFFOLD state: one control-variate dict per client + one global.
    server_controls: Optional[Dict[str, torch.Tensor]] = None
    client_controls: Optional[Dict[int, Dict[str, torch.Tensor]]] = None
    if strategy == "scaffold":
        server_controls = OrderedDict((k, torch.zeros_like(v)) for k, v in global_state.items())
        client_controls = {
            cid: OrderedDict((k, torch.zeros_like(v)) for k, v in global_state.items())
            for cid in client_ids
        }

    # AEMA state: running EMA of the global model across rounds.
    aema_ema_state: Optional[Dict[str, torch.Tensor]] = None

    working_model = model_fn()  # reused scratch model for local training / eval
    history: List[Dict[str, float]] = []

    for round_idx in range(1, num_rounds + 1):
        client_states = []
        client_num_samples = []
        client_losses = []
        client_control_deltas = []

        for cid in client_ids:
            ds = client_datasets[cid]
            local_seed = seed * 10_000 + round_idx * 100 + cid

            if strategy == "fedprox":
                new_state, n_samples, loss, _ = local_train(
                    working_model, global_state, ds, local_epochs, lr, batch_size, device,
                    prox_mu=prox_mu, seed=local_seed,
                )
            elif strategy == "scaffold":
                new_state, n_samples, loss, control_delta = local_train(
                    working_model, global_state, ds, local_epochs, lr, batch_size, device,
                    scaffold=True,
                    local_control=client_controls[cid],
                    global_control=server_controls,
                    seed=local_seed,
                )
                client_control_deltas.append(control_delta)
                # Update this client's stored control variate for next time it's selected.
                for k in client_controls[cid]:
                    client_controls[cid][k] = client_controls[cid][k] + control_delta[k]
            else:  # fedavg, aema (aema's client-level step is plain local SGD)
                new_state, n_samples, loss, _ = local_train(
                    working_model, global_state, ds, local_epochs, lr, batch_size, device,
                    seed=local_seed,
                )

            client_states.append(new_state)
            client_num_samples.append(n_samples)
            client_losses.append(loss)

        # --- Server-side aggregation ---
        extra_log: Dict[str, float] = {}
        if strategy == "fedavg":
            global_state = aggregators.fedavg_aggregate(client_states, client_num_samples)
        elif strategy == "fedprox":
            global_state = aggregators.fedprox_aggregate(client_states, client_num_samples)
        elif strategy == "scaffold":
            global_state, server_controls = aggregators.scaffold_aggregate(
                client_states, client_num_samples, client_control_deltas,
                server_controls, num_clients_total,
            )
        elif strategy == "aema":
            global_state, heterogeneity, beta = aggregators.aema_aggregate(
                client_states, client_num_samples, aema_ema_state,
                beta_min=aema_beta_min, beta_max=aema_beta_max, sensitivity=aema_sensitivity,
            )
            aema_ema_state = global_state
            extra_log["aema_heterogeneity"] = heterogeneity
            extra_log["aema_beta"] = beta

        # --- Evaluation ---
        eval_metrics = evaluate(working_model, global_state, test_dataset, device)
        avg_client_loss = sum(client_losses) / len(client_losses)

        record = {
            "round": round_idx,
            "test_loss": eval_metrics["loss"],
            "test_accuracy": eval_metrics["accuracy"],
            "avg_client_train_loss": avg_client_loss,
        }
        record.update(extra_log)
        history.append(record)

    return history
