"""Tests for src/fl_client.py -- local training math (plain SGD, FedProx, SCAFFOLD)."""

from collections import OrderedDict

import torch
from torch.utils.data import TensorDataset

from src.model import SmallCNN
from src.fl_client import local_train


def _tiny_dataset(n=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    return TensorDataset(x, y)


def test_local_train_plain_returns_valid_state_and_sample_count():
    torch.manual_seed(0)
    model = SmallCNN()
    global_state = OrderedDict((k, v.clone()) for k, v in model.state_dict().items())
    ds = _tiny_dataset(n=20)

    new_state, n_samples, loss, control_delta = local_train(
        model, global_state, ds, local_epochs=1, lr=0.01, batch_size=4, device=torch.device("cpu"),
    )

    assert n_samples == 20
    assert control_delta is None
    assert loss == loss  # not NaN
    assert set(new_state.keys()) == set(global_state.keys())
    # Weights should have changed after training (not identical to init).
    changed = any(not torch.allclose(new_state[k], global_state[k]) for k in new_state)
    assert changed


def test_fedprox_pulls_local_weights_closer_to_global_with_higher_mu():
    """With a higher proximal coefficient mu, local training should end up
    CLOSER (in weight space) to the starting global model than with mu=0,
    all else equal -- that is FedProx's entire purpose."""
    torch.manual_seed(0)
    ds = _tiny_dataset(n=32, seed=1)

    def run_with_mu(mu):
        torch.manual_seed(123)
        model = SmallCNN()
        global_state = OrderedDict((k, v.clone()) for k, v in model.state_dict().items())
        new_state, _, _, _ = local_train(
            model, global_state, ds, local_epochs=3, lr=0.05, batch_size=8,
            device=torch.device("cpu"), prox_mu=mu, seed=7,
        )
        dist = sum(torch.norm(new_state[k].float() - global_state[k].float()).item() ** 2 for k in new_state) ** 0.5
        return dist

    dist_no_prox = run_with_mu(0.0)
    dist_high_prox = run_with_mu(5.0)

    assert dist_high_prox < dist_no_prox, (
        f"expected FedProx with mu=5.0 to drift less from global model than mu=0, "
        f"got dist_high_prox={dist_high_prox:.4f} dist_no_prox={dist_no_prox:.4f}"
    )


def test_scaffold_returns_control_delta_with_matching_keys():
    torch.manual_seed(0)
    model = SmallCNN()
    global_state = OrderedDict((k, v.clone()) for k, v in model.state_dict().items())
    local_control = OrderedDict((k, torch.zeros_like(v)) for k, v in global_state.items())
    global_control = OrderedDict((k, torch.zeros_like(v)) for k, v in global_state.items())
    ds = _tiny_dataset(n=16)

    new_state, n_samples, loss, control_delta = local_train(
        model, global_state, ds, local_epochs=1, lr=0.02, batch_size=4,
        device=torch.device("cpu"), scaffold=True,
        local_control=local_control, global_control=global_control,
    )

    assert control_delta is not None
    assert set(control_delta.keys()) == set(global_state.keys())
    # With zero-initialized controls, the delta should be finite (no NaNs/infs).
    for k, v in control_delta.items():
        assert torch.isfinite(v).all()
