"""
fl_client.py
------------
Client-side local training logic shared by all aggregation strategies. A
single `local_train` function handles the plain case (used by FedAvg and as
the base of AEMA's fresh-average step) and optional strategy-specific
behavior:

  - FedProx: pass `prox_mu > 0` to add a proximal penalty term
    (mu/2) * ||w - w_global||^2 to the local loss, discouraging the local
    model from drifting far from the global model it started from.

  - SCAFFOLD: pass `scaffold=True` with the client's local control variate
    and the server's global control variate; each local SGD step is
    corrected by (c_global - c_local), and the client's control variate is
    updated at the end of local training (Option II from Karimireddy et al.
    2020: c_i^{new} = c_i^{old} - c_global + (1/(K*lr)) * (w_global - w_local)).
"""

from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def _clone_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return OrderedDict((k, v.clone().detach()) for k, v in state.items())


def local_train(
    model: nn.Module,
    global_state: Dict[str, torch.Tensor],
    dataset: Dataset,
    local_epochs: int,
    lr: float,
    batch_size: int,
    device: torch.device,
    prox_mu: float = 0.0,
    scaffold: bool = False,
    local_control: Optional[Dict[str, torch.Tensor]] = None,
    global_control: Optional[Dict[str, torch.Tensor]] = None,
    seed: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], int, float, Optional[Dict[str, torch.Tensor]]]:
    """Run local training on one client's data starting from `global_state`.

    Args:
        model: a model instance (architecture only; weights are overwritten
            with `global_state` before training).
        global_state: the current global model weights to initialize from.
        dataset: this client's local training dataset (a Subset).
        local_epochs: number of local passes over the client's data (E).
        lr: local SGD learning rate.
        batch_size: local minibatch size.
        device: torch device ('cpu' here).
        prox_mu: FedProx proximal term coefficient. 0 disables it (plain
            local SGD, used by FedAvg/SCAFFOLD/AEMA).
        scaffold: if True, apply SCAFFOLD's control-variate correction to
            each local gradient step and return the updated local control
            variate delta.
        local_control / global_control: required if scaffold=True. Per-
            parameter control-variate tensors (same shape as model params).
        seed: optional per-client seed for reproducible minibatch ordering.

    Returns:
        (new_local_state, num_samples, avg_local_loss, control_delta_or_None)

        control_delta is `None` unless scaffold=True, in which case it is the
        dict of (new_local_control - old_local_control) tensors, to be summed
        server-side in `scaffold_aggregate`.
    """
    if seed is not None:
        torch.manual_seed(seed)

    model.load_state_dict(global_state)
    model.to(device)
    model.train()

    global_state_cpu = _clone_state(global_state)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    num_local_steps = 0
    total_loss = 0.0
    num_batches = 0

    param_names = [n for n, _ in model.named_parameters()]

    for _epoch in range(local_epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)

            if prox_mu > 0.0:
                prox_term = 0.0
                for name, param in model.named_parameters():
                    prox_term = prox_term + torch.sum((param - global_state_cpu[name]) ** 2)
                loss = loss + (prox_mu / 2.0) * prox_term

            loss.backward()

            if scaffold:
                # SCAFFOLD gradient correction: g_corrected = g - c_local + c_global
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            correction = global_control[name] - local_control[name]
                            param.grad.add_(correction)

            optimizer.step()
            num_local_steps += 1
            total_loss += float(loss.item())
            num_batches += 1

    new_local_state = _clone_state(model.state_dict())
    avg_loss = total_loss / max(num_batches, 1)
    num_samples = len(dataset)

    control_delta = None
    if scaffold:
        # SCAFFOLD "Option II" control variate update:
        # c_i^{new} = c_i^{old} - c_global + (1 / (num_local_steps * lr)) * (w_global - w_local)
        control_delta = OrderedDict()
        denom = max(num_local_steps, 1) * lr
        new_local_control = OrderedDict()
        for name in param_names:
            new_local_control[name] = (
                local_control[name]
                - global_control[name]
                + (global_state_cpu[name] - new_local_state[name]) / denom
            )
            control_delta[name] = new_local_control[name] - local_control[name]

    return new_local_state, num_samples, avg_loss, control_delta


if __name__ == "__main__":
    print("fl_client.py: local_train() defined. Run tests/ for coverage.")
