"""Tests for src/aggregators.py -- the weight-update math of each aggregator."""

from collections import OrderedDict

import math
import torch

from src.aggregators import (
    fedavg_aggregate,
    fedprox_aggregate,
    scaffold_aggregate,
    compute_round_heterogeneity,
    adaptive_momentum,
    aema_aggregate,
)


def _make_client_states(values, key="w"):
    """Build a list of 1-key state_dicts, each a constant tensor of given value."""
    return [OrderedDict({key: torch.full((3,), float(v))}) for v in values]


def test_fedavg_matches_hand_computed_weighted_average():
    # Two clients: w=[1,1,1] with n=10 samples, w=[3,3,3] with n=30 samples.
    client_states = _make_client_states([1.0, 3.0])
    ns = [10, 30]
    result = fedavg_aggregate(client_states, ns)
    # Expected: (10*1 + 30*3) / 40 = (10 + 90)/40 = 2.5
    expected = (10 * 1.0 + 30 * 3.0) / 40.0
    assert torch.allclose(result["w"], torch.full((3,), expected), atol=1e-6)


def test_fedavg_equal_weights_is_plain_mean():
    client_states = _make_client_states([2.0, 4.0, 6.0])
    ns = [5, 5, 5]
    result = fedavg_aggregate(client_states, ns)
    assert torch.allclose(result["w"], torch.full((3,), 4.0), atol=1e-6)


def test_fedprox_aggregation_equals_fedavg_math():
    # FedProx's server-side rule is identical to FedAvg's weighted average
    # (the proximal term only affects client-side local training).
    client_states = _make_client_states([1.0, 3.0, 5.0])
    ns = [1, 2, 3]
    fedavg_result = fedavg_aggregate(client_states, ns)
    fedprox_result = fedprox_aggregate(client_states, ns)
    assert torch.allclose(fedavg_result["w"], fedprox_result["w"], atol=1e-6)


def test_scaffold_aggregate_weighted_avg_and_control_update():
    client_states = _make_client_states([2.0, 4.0])
    ns = [1, 1]
    # control deltas: client 0 contributes +1, client 1 contributes +3 -> sum=4
    control_deltas = [
        OrderedDict(w=torch.full((3,), 1.0)),
        OrderedDict(w=torch.full((3,), 3.0)),
    ]
    server_controls = OrderedDict(w=torch.zeros(3))
    num_clients_total = 4  # only 2 of 4 clients participated this round

    new_state, new_controls = scaffold_aggregate(
        client_states, ns, control_deltas, server_controls, num_clients_total
    )

    # Model weights: plain weighted average of [2,4] with equal weights = 3.
    assert torch.allclose(new_state["w"], torch.full((3,), 3.0), atol=1e-6)
    # Controls: c_new = c_old + sum(deltas)/num_clients_total = 0 + 4/4 = 1.
    assert torch.allclose(new_controls["w"], torch.full((3,), 1.0), atol=1e-6)


def test_adaptive_momentum_is_bounded_and_monotonic_in_heterogeneity():
    beta_min, beta_max = 0.1, 0.9
    low = adaptive_momentum(0.0, beta_min=beta_min, beta_max=beta_max, sensitivity=8.0)
    mid = adaptive_momentum(0.15, beta_min=beta_min, beta_max=beta_max, sensitivity=8.0)
    high = adaptive_momentum(1.0, beta_min=beta_min, beta_max=beta_max, sensitivity=8.0)

    # At heterogeneity=0 the sigmoid is at 0.5, so beta should be the midpoint.
    assert math.isclose(low, (beta_min + beta_max) / 2, rel_tol=1e-6)
    # Momentum must be monotonically non-decreasing in heterogeneity.
    assert low <= mid <= high
    # Must always stay within [beta_min, beta_max].
    for h in [-5.0, -1.0, 0.0, 0.3, 2.0, 100.0]:
        b = adaptive_momentum(h, beta_min=beta_min, beta_max=beta_max, sensitivity=8.0)
        assert beta_min - 1e-9 <= b <= beta_max + 1e-9


def test_compute_round_heterogeneity_zero_when_clients_agree():
    # All clients return identical weights -> zero disagreement.
    client_states = _make_client_states([5.0, 5.0, 5.0, 5.0])
    h = compute_round_heterogeneity(client_states)
    assert h == 0.0


def test_compute_round_heterogeneity_positive_when_clients_disagree():
    client_states = _make_client_states([0.0, 10.0])
    h = compute_round_heterogeneity(client_states)
    assert h > 0.0


def test_aema_first_round_equals_fresh_average_no_history():
    client_states = _make_client_states([1.0, 3.0])
    ns = [1, 1]
    new_ema, heterogeneity, beta = aema_aggregate(client_states, ns, prev_global_ema=None)
    # First round: no history to blend with, so EMA == fresh weighted average.
    assert torch.allclose(new_ema["w"], torch.full((3,), 2.0), atol=1e-6)


def test_aema_blends_prev_ema_with_fresh_average_using_beta():
    prev_ema = OrderedDict(w=torch.full((3,), 0.0))
    client_states = _make_client_states([10.0, 10.0])  # clients agree -> low heterogeneity -> low beta
    ns = [1, 1]
    new_ema, heterogeneity, beta = aema_aggregate(
        client_states, ns, prev_global_ema=prev_ema, beta_min=0.1, beta_max=0.9, sensitivity=8.0
    )
    fresh_avg = 10.0
    expected = beta * 0.0 + (1 - beta) * fresh_avg
    assert torch.allclose(new_ema["w"], torch.full((3,), expected), atol=1e-5)
    # Clients agree perfectly here (identical weights) -> heterogeneity should be 0 -> beta at midpoint.
    assert heterogeneity == 0.0
    assert math.isclose(beta, 0.5, rel_tol=1e-6)


def test_aema_high_disagreement_biases_toward_history_more_than_low_disagreement():
    prev_ema = OrderedDict(w=torch.full((3,), 0.0))
    ns = [1, 1]

    agree_states = _make_client_states([10.0, 10.0])
    disagree_states = _make_client_states([-50.0, 70.0])  # same mean (10) as agree case, high spread

    ema_agree, h_agree, beta_agree = aema_aggregate(agree_states, ns, prev_global_ema=prev_ema)
    ema_disagree, h_disagree, beta_disagree = aema_aggregate(disagree_states, ns, prev_global_ema=prev_ema)

    assert h_disagree > h_agree
    assert beta_disagree > beta_agree
    # Higher beta means the result stays closer to the previous EMA (0.0) than
    # the low-disagreement case, even though both fresh averages equal 10.0.
    assert ema_disagree["w"][0].item() < ema_agree["w"][0].item()
