"""
aggregators.py
---------------
Server-side aggregation strategies for federated learning. All aggregators
operate on `state_dict`-style ordered dicts of tensors (PyTorch model
parameters), so they are model-agnostic given a fixed architecture.

Implements:
  1. FedAvg     - McMahan et al., 2017. Weighted average of client weights.
  2. FedProx    - Li et al., 2020. FedAvg-style aggregation; the proximal
                  term itself is applied client-side (see fl_client.py) to
                  penalize local drift from the global model. Aggregation on
                  the server is identical to FedAvg.
  3. SCAFFOLD   - Karimireddy et al., 2020. Server + client control variates
                  correct for "client drift" caused by heterogeneous local
                  data. The server aggregates both model weights and the
                  control-variate updates.
  4. AEMA       - "Adaptive Exponential Moving-Average" aggregator (this
                  project's contribution). The server keeps a running EMA of
                  the global model across rounds. The EMA decay/momentum is
                  *adapted every round* based on how much the current round's
                  client updates disagree with each other (their pairwise
                  weight-space variance). High disagreement (high client
                  heterogeneity signal) -> higher momentum -> trust the old
                  running average more. Low disagreement -> lower momentum ->
                  trust the fresh aggregate more.

All aggregators share a common interface: `aggregate(client_states, weights, **kwargs)`
returns a new global `state_dict`.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import torch


def _weighted_average(
    client_states: List[Dict[str, torch.Tensor]], weights: List[float]
) -> Dict[str, torch.Tensor]:
    """Compute a weighted average of a list of state_dicts.

    new_param[k] = sum_i( weights[i] * client_states[i][k] ) / sum(weights)

    This is the mathematical core shared by FedAvg, FedProx's server step,
    and SCAFFOLD's model-weight aggregation.
    """
    total_weight = float(sum(weights))
    assert total_weight > 0, "sum of client weights must be > 0"
    norm_weights = [w / total_weight for w in weights]

    avg_state: Dict[str, torch.Tensor] = OrderedDict()
    keys = client_states[0].keys()
    for k in keys:
        stacked = torch.stack(
            [client_states[i][k].float() * norm_weights[i] for i in range(len(client_states))],
            dim=0,
        )
        avg_state[k] = stacked.sum(dim=0)
    return avg_state


# ---------------------------------------------------------------------------
# 1. FedAvg
# ---------------------------------------------------------------------------
def fedavg_aggregate(
    client_states: List[Dict[str, torch.Tensor]],
    client_num_samples: List[int],
) -> Dict[str, torch.Tensor]:
    """Standard FedAvg: sample-count-weighted average of client model weights.

    global_w_{t+1} = sum_i ( n_i / sum(n) ) * w_i

    where n_i is the number of local training samples on client i and w_i is
    client i's locally-updated model weights after local training.
    """
    return _weighted_average(client_states, [float(n) for n in client_num_samples])


# ---------------------------------------------------------------------------
# 2. FedProx
# ---------------------------------------------------------------------------
def fedprox_aggregate(
    client_states: List[Dict[str, torch.Tensor]],
    client_num_samples: List[int],
) -> Dict[str, torch.Tensor]:
    """FedProx server-side aggregation.

    FedProx (Li et al., 2020) modifies the *local objective* each client
    optimizes by adding a proximal term (mu/2) * ||w - w_global||^2 that
    penalizes local models from drifting too far from the last global model
    (see `fl_client.py::local_train`, `prox_mu` argument). The server-side
    aggregation rule itself is unchanged from FedAvg: a sample-weighted
    average of the resulting client weights. We keep it as a separate
    function (rather than reusing fedavg_aggregate directly) so the
    benchmark can log/attribute results per named strategy and so that the
    proximal-specific aggregation could later diverge (e.g. adaptive mu)
    without touching FedAvg.
    """
    return _weighted_average(client_states, [float(n) for n in client_num_samples])


# ---------------------------------------------------------------------------
# 3. SCAFFOLD
# ---------------------------------------------------------------------------
def scaffold_aggregate(
    client_states: List[Dict[str, torch.Tensor]],
    client_num_samples: List[int],
    client_control_deltas: List[Dict[str, torch.Tensor]],
    server_controls: Dict[str, torch.Tensor],
    num_clients_total: int,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """SCAFFOLD server-side aggregation (Karimireddy et al., 2020).

    SCAFFOLD maintains a *control variate* c (one global copy `server_controls`,
    one local copy per client) used to correct the direction of local SGD
    steps for client drift. After local training, each client i returns:
      - its updated model weights w_i
      - its control-variate delta: dc_i = c_i^{new} - c_i^{old}

    Server updates:
      global_w_{t+1} = sum_i (n_i / sum(n)) * w_i                    (weighted avg, as FedAvg)
      c_{t+1}        = c_t + (1 / num_clients_total) * sum_i dc_i    (control variate update)

    Args:
        client_states: locally-trained weights per participating client.
        client_num_samples: sample counts per participating client (for the weighted avg).
        client_control_deltas: dc_i per participating client (same keys as model state).
        server_controls: current global control variate c_t (same keys as model state).
        num_clients_total: total number of clients in the federation (not just
            those participating this round) -- SCAFFOLD normalizes the control
            update by the *total* client population size.

    Returns:
        (new_global_state, new_server_controls)
    """
    new_global_state = _weighted_average(client_states, [float(n) for n in client_num_samples])

    new_server_controls: Dict[str, torch.Tensor] = OrderedDict()
    keys = server_controls.keys()
    for k in keys:
        delta_sum = torch.stack(
            [client_control_deltas[i][k].float() for i in range(len(client_control_deltas))],
            dim=0,
        ).sum(dim=0)
        new_server_controls[k] = server_controls[k].float() + delta_sum / float(num_clients_total)

    return new_global_state, new_server_controls


# ---------------------------------------------------------------------------
# 4. AEMA - Adaptive Exponential Moving-Average aggregator (novel contribution)
# ---------------------------------------------------------------------------
def compute_round_heterogeneity(
    client_states: List[Dict[str, torch.Tensor]],
    reference_keys: Optional[List[str]] = None,
) -> float:
    """Measure how much this round's client updates disagree with each other.

    We flatten each client's state_dict into a single parameter vector, then
    compute the mean pairwise Euclidean distance between all pairs of client
    vectors, normalized by the mean parameter-vector norm (so the score is
    roughly scale-invariant across model sizes / training stages).

        flat_i = concat(client_states[i][k] for k in reference_keys)
        raw_disagreement = mean_{i<j} || flat_i - flat_j ||_2
        heterogeneity = raw_disagreement / (mean_i ||flat_i||_2 + eps)

    A value near 0 means clients converged to nearly identical weights this
    round (low heterogeneity / low client drift). Larger values mean clients
    pulled the model in substantially different directions (high
    heterogeneity, e.g. from non-IID local label distributions).
    """
    keys = reference_keys or list(client_states[0].keys())
    flats = [
        torch.cat([client_states[i][k].float().flatten() for k in keys])
        for i in range(len(client_states))
    ]
    stacked = torch.stack(flats, dim=0)  # (num_clients, D)

    n = stacked.shape[0]
    if n < 2:
        return 0.0

    pairwise_dists = []
    for i in range(n):
        for j in range(i + 1, n):
            pairwise_dists.append(torch.norm(stacked[i] - stacked[j], p=2).item())
    raw_disagreement = sum(pairwise_dists) / len(pairwise_dists)

    mean_norm = torch.mean(torch.norm(stacked, p=2, dim=1)).item()
    eps = 1e-8
    heterogeneity = raw_disagreement / (mean_norm + eps)
    return float(heterogeneity)


def adaptive_momentum(
    heterogeneity: float,
    beta_min: float = 0.1,
    beta_max: float = 0.9,
    sensitivity: float = 8.0,
) -> float:
    """Map a round's heterogeneity score to an EMA momentum coefficient beta
    via a logistic (sigmoid) squashing function, so momentum increases
    smoothly and boundedly as client disagreement grows:

        beta(h) = beta_min + (beta_max - beta_min) * sigmoid(sensitivity * (h - h0))

    where h0 is an implicit centering point (fixed at 0 here; in practice the
    raw heterogeneity scores observed in this benchmark's non-IID CIFAR-10
    setting fall roughly in [0, 0.3], so `sensitivity=8.0` puts the useful
    part of the sigmoid's S-curve in that range). beta_min / beta_max bound
    the coefficient so AEMA never fully ignores new updates (beta=1) or fully
    ignores history (beta=0).

    Interpretation:
        beta -> beta_min : clients agree a lot this round -> lean on the
                            fresh weighted average (like plain FedAvg).
        beta -> beta_max : clients disagree a lot this round -> lean on the
                            running historical average (dampen the noisy,
                            high-heterogeneity update).
    """
    sig = 1.0 / (1.0 + math.exp(-sensitivity * heterogeneity))
    beta = beta_min + (beta_max - beta_min) * sig
    return float(beta)


def aema_aggregate(
    client_states: List[Dict[str, torch.Tensor]],
    client_num_samples: List[int],
    prev_global_ema: Optional[Dict[str, torch.Tensor]],
    beta_min: float = 0.1,
    beta_max: float = 0.9,
    sensitivity: float = 8.0,
) -> Tuple[Dict[str, torch.Tensor], float, float]:
    """AEMA: Adaptive Exponential Moving-Average aggregation.

    Step 1 - Compute this round's plain FedAvg-style weighted average of
             client updates:
                 fresh_avg = sum_i (n_i / sum(n)) * w_i

    Step 2 - Compute this round's client-disagreement / heterogeneity score h
             via `compute_round_heterogeneity` (mean normalized pairwise
             distance between client weight vectors).

    Step 3 - Map h to an adaptive momentum coefficient beta_t via
             `adaptive_momentum` (a bounded sigmoid of h).

    Step 4 - Update the server's running EMA of the global model:

                 global_ema_{t+1} = beta_t * global_ema_t + (1 - beta_t) * fresh_avg

             On the very first round (no previous EMA), global_ema_1 =
             fresh_avg (beta has no history to blend with yet).

    This is a *server-side* smoothing mechanism: unlike FedAvg/FedProx/
    SCAFFOLD, which each round's global model IS that round's aggregate,
    AEMA's global model is a heterogeneity-aware running average across
    rounds, intended to damp the destabilizing effect of highly divergent
    client updates under non-IID data while still tracking fresh information
    when clients broadly agree.

    Returns:
        (new_global_ema_state, heterogeneity_score, beta_used)
    """
    fresh_avg = _weighted_average(client_states, [float(n) for n in client_num_samples])
    heterogeneity = compute_round_heterogeneity(client_states)
    beta = adaptive_momentum(heterogeneity, beta_min=beta_min, beta_max=beta_max, sensitivity=sensitivity)

    if prev_global_ema is None:
        new_ema = fresh_avg
    else:
        new_ema = OrderedDict()
        for k in fresh_avg.keys():
            new_ema[k] = beta * prev_global_ema[k].float() + (1.0 - beta) * fresh_avg[k]

    return new_ema, heterogeneity, beta


if __name__ == "__main__":
    # Tiny smoke test with random "client weights".
    torch.manual_seed(0)
    fake_clients = [
        OrderedDict(w=torch.randn(4, 4), b=torch.randn(4)) for _ in range(5)
    ]
    fake_ns = [10, 20, 15, 5, 25]

    avg = fedavg_aggregate(fake_clients, fake_ns)
    print("FedAvg output keys:", list(avg.keys()))

    ema, h, beta = aema_aggregate(fake_clients, fake_ns, prev_global_ema=None)
    print(f"AEMA round1 heterogeneity={h:.4f} beta={beta:.4f}")
    ema2, h2, beta2 = aema_aggregate(fake_clients, fake_ns, prev_global_ema=ema)
    print(f"AEMA round2 heterogeneity={h2:.4f} beta={beta2:.4f}")
