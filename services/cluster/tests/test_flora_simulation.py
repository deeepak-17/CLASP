"""FLoRA baseline in the simulation (Phase III, P2, Mon Nov 30).

FLoRA (Wang et al., NeurIPS 2024): clients train fresh width-r LoRA adapters
(A and B) on a frozen base; the server stacks them into a k*r-wide adapter
whose product is exactly the weighted sum of the client updates, merges that
into the shared model, and the next round starts from fresh adapters. Each
test checks one claim the baseline depends on.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cluster.adapter_format import random_adapter  # noqa: E402
from cluster.simulation import (  # noqa: E402
    fresh_local_adapter,
    make_real_clients,
    normalized_weights,
    run_federated,
    run_flora,
    run_flora_round,
    run_round,
    shared_base,
)

DIM, RANK, SEED, K = 16, 16, 0, 6


def _clients(n: int = K, local_steps: int = 10, lr: float = 0.5):
    return make_real_clients(n=n, dim=DIM, rank=RANK, local_steps=local_steps, seed=SEED, lr=lr)


def _scaled_delta(adapter, m):
    p = adapter.modules[0][m]
    return adapter.scaling * (p["lora_B"].astype(np.float64) @ p["lora_A"].astype(np.float64))


def test_weights_are_declared_and_normalized():
    clients = _clients(n=3)
    declared = {"client-0": 1.0, "client-1": 2.0, "client-2": 5.0}
    w = normalized_weights(clients, declared)
    assert w == pytest.approx([1 / 8, 2 / 8, 5 / 8])
    assert sum(w) == pytest.approx(1.0)
    assert normalized_weights(clients, None) == pytest.approx([1 / 3] * 3)  # equal num_examples
    with pytest.raises(ValueError, match="positive"):
        normalized_weights(clients, {**declared, "client-1": 0.0})


def test_stacking_reproduces_the_exact_weighted_sum_of_client_updates():
    clients = _clients()
    base = shared_base(clients)
    declared = {c.client_id: float(i + 1) for i, c in enumerate(clients)}  # unequal on purpose
    result = run_flora_round(clients, base, seed=SEED, client_weights=declared)
    coeffs = np.arange(1, K + 1) / sum(range(1, K + 1))
    assert result.weights == pytest.approx(list(coeffs))
    # Independent reference: each client's final local adapter, scaled and weighted once.
    for m in result.adapter.target_modules:
        exact = sum(c * _scaled_delta(u, m) for c, u in zip(coeffs, result.updates))
        np.testing.assert_allclose(result.correction[m], exact, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(_scaled_delta(result.adapter, m), exact, rtol=1e-5, atol=1e-8)
    assert result.reconstruction_rel_err < 1e-6


def test_output_shapes_width_and_scaling():
    clients = _clients()
    result = run_flora_round(clients, shared_base(clients), seed=SEED)
    out = result.adapter
    assert result.local_width == RANK
    assert result.output_width == out.rank == K * RANK == 96  # factor width, not matrix rank
    assert out.scaling == pytest.approx(clients[0].model.scaling)  # alpha/rank preserved
    for m in out.target_modules:
        assert out.modules[0][m]["lora_B"].shape == (DIM, K * RANK)
        assert out.modules[0][m]["lora_A"].shape == (K * RANK, DIM)
        # here dim=16 < 96, so the actual matrix rank is capped well below the width
        assert np.linalg.matrix_rank(result.correction[m]) <= DIM


def test_weight_is_applied_once_to_b_not_to_a():
    clients = _clients(n=2)
    result = run_flora_round(clients, shared_base(clients), seed=SEED, client_weights={"client-0": 3, "client-1": 1})
    m = result.adapter.target_modules[0]
    stacked = result.adapter.modules[0][m]
    local = [u.modules[0][m] for u in result.updates]
    assert all(u.rank == RANK for u in result.updates)
    np.testing.assert_allclose(stacked["lora_A"][:RANK], local[0]["lora_A"], rtol=1e-6)
    np.testing.assert_allclose(stacked["lora_B"][:, :RANK], 0.75 * local[0]["lora_B"], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(stacked["lora_B"][:, RANK:], 0.25 * local[1]["lora_B"], rtol=1e-5, atol=1e-8)


def test_local_training_keeps_base_frozen_and_trains_both_factors():
    clients = _clients(n=3)
    for c in clients:
        assert all(not p.requires_grad for p in c.model.base.values())
        assert all(p.requires_grad for p in c.model.lora_a.values())
        assert all(p.requires_grad for p in c.model.lora_b.values())
    base = shared_base(clients)
    result = run_flora_round(clients, base, seed=SEED)
    for cid in result.a_change:
        assert result.a_change[cid] > 0 and result.b_change[cid] > 0


def test_base_change_during_local_training_is_caught():
    client = _clients(n=1)[0]
    client.model.base[client.model.target_modules[0]].requires_grad_(True)  # break the freeze
    with pytest.raises(RuntimeError, match="base weights changed"):
        client.train_local(fresh_local_adapter(client, 0, 0, SEED))


def test_next_round_uses_fresh_width_r_adapters_with_b_zero():
    clients = _clients(n=3)
    a0 = fresh_local_adapter(clients[0], round_id=0, index=0, seed=SEED)
    a1 = fresh_local_adapter(clients[0], round_id=1, index=0, seed=SEED)
    other = fresh_local_adapter(clients[1], round_id=0, index=1, seed=SEED)
    m = a0.target_modules[0]
    assert a0.rank == a1.rank == RANK
    assert not np.array_equal(a0.modules[0][m]["lora_A"], a1.modules[0][m]["lora_A"])
    assert not np.array_equal(a0.modules[0][m]["lora_A"], other.modules[0][m]["lora_A"])
    assert all(not a0.modules[0][n]["lora_B"].any() for n in a0.target_modules)


def test_each_correction_is_applied_exactly_once_and_earlier_learning_is_kept():
    clients = _clients()
    base0 = shared_base(clients)
    results = run_flora(clients, num_rounds=4, seed=SEED)
    prev = base0
    for r in results:
        for m in r.base:
            np.testing.assert_allclose(r.base[m], prev[m] + r.correction[m], rtol=0, atol=1e-12)
        prev = r.base
    for m in base0:
        total = sum(r.correction[m] for r in results)
        np.testing.assert_allclose(results[-1].base[m], base0[m] + total, atol=1e-10)
    # With B = 0 the fresh adapter adds nothing, so a client's starting model IS
    # the merged model: the correction is not double-counted through the adapter.
    c = clients[0]
    c.model.set_base(results[-1].base)
    c.model.set_adapter(fresh_local_adapter(c, 99, 0, SEED))
    with torch.no_grad():
        start_out = c.model(c.x)
    w = {m: torch.from_numpy(results[-1].base[m]).float() for m in results[-1].base}
    h = c.x
    for m in c.model.target_modules:
        h = h @ w[m].T
    torch.testing.assert_close(start_out, h)


def test_several_rounds_run_without_dimension_errors_and_loss_falls():
    clients = _clients(local_steps=20)
    results = run_federated(clients, num_rounds=5, aggregation="flora", seed=SEED)
    assert len(results) == 5
    assert all(r.output_width == K * RANK for r in results)
    assert all(r.reconstruction_rel_err < 1e-6 for r in results)
    losses = [r.post_merge_loss for r in results]
    assert losses[-1] < losses[0]
    for c in clients:
        assert c.model.rank == RANK  # local width never grows


def test_shared_start_adapter_is_used_and_must_have_b_zero():
    clients = _clients(n=3)
    base = shared_base(clients)
    start = random_adapter(DIM, DIM, rank=RANK, seed=SEED)
    res = run_flora_round(clients, base, seed=SEED, start=start)
    m = start.target_modules[0]
    stacked_a = res.adapter.modules[0][m]["lora_A"]
    assert stacked_a.shape == (3 * RANK, DIM) and res.output_width == 3 * RANK
    bad = random_adapter(DIM, DIM, rank=RANK, seed=SEED)
    bad.modules[0][m]["lora_B"] = np.ones_like(bad.modules[0][m]["lora_B"])
    with pytest.raises(ValueError, match="B = 0"):
        run_flora_round(clients, base, seed=SEED, start=bad)


def test_run_round_points_flora_to_the_merge_loop():
    with pytest.raises(ValueError, match="run_flora_round"):
        run_round(_clients(n=2), random_adapter(DIM, DIM, rank=RANK, seed=SEED), aggregation="flora")


def test_shared_base_rejects_mismatched_clients():
    a = _clients(n=1)[0]
    b = make_real_clients(n=1, dim=DIM, rank=RANK, seed=SEED + 1)[0]
    with pytest.raises(ValueError, match="differs"):
        shared_base([a, b])


@pytest.mark.parametrize("mode", ["naive", "svd"])
def test_other_modes_still_run_through_run_federated(mode):
    clients = make_real_clients(n=3, dim=DIM, rank=4, local_steps=5, seed=SEED)
    results = run_federated(clients, random_adapter(DIM, DIM, rank=4, seed=SEED), num_rounds=2, aggregation=mode)
    assert len(results) == 2 and results[-1].adapter.rank == 4
