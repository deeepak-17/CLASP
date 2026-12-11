"""FFA-LoRA baseline in the simulation (Phase III, P2, Wed Nov 25).

FFA-LoRA (Sun et al., ICLR 2024): one random A0 per module, shared by every
client and frozen; only B trains; the server averages B. Each test checks one
claim the baseline depends on.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cluster.adapter_format import random_adapter  # noqa: E402
from cluster.aggregation import exact_average_delta  # noqa: E402
from cluster.client import LoRAClient, ToyLoRAModel  # noqa: E402
from cluster.simulation import make_real_clients, run_federated, run_round  # noqa: E402

DIM, RANK, SEED = 16, 4, 0


def _a0():
    """The shared initial adapter: A0 ~ N(0, 0.02), B = 0 (PEFT init)."""
    return random_adapter(DIM, DIM, rank=RANK, seed=SEED)


def _ffa_clients(n: int = 3, local_steps: int = 10):
    return make_real_clients(
        n=n, dim=DIM, rank=RANK, local_steps=local_steps, seed=SEED, freeze_a=True, lr=0.5
    )


def _a_of(adapter):
    return {m: adapter.modules[0][m]["lora_A"] for m in adapter.target_modules}


def test_freeze_a_excludes_a_from_the_optimizer():
    model = ToyLoRAModel(dim=DIM, rank=RANK, freeze_a=True)
    assert all(not p.requires_grad for p in model.lora_a.values())
    assert all(p.requires_grad for p in model.lora_b.values())
    client = LoRAClient("c", model, (torch.zeros(2, DIM), torch.zeros(2, DIM)))
    trainable = {id(p) for p in client._trainable()}
    assert trainable == {id(p) for p in model.lora_b.values()}
    # base weights stay frozen as before
    assert all(not p.requires_grad for p in model.base.values())


def test_default_mode_still_trains_a():
    model = ToyLoRAModel(dim=DIM, rank=RANK)
    assert all(p.requires_grad for p in model.lora_a.values())


def test_local_training_leaves_a_unchanged_and_moves_b():
    client = _ffa_clients(n=1)[0]
    start = _a0()
    client.train_local(start)
    trained = client.model.get_adapter()
    for m in start.target_modules:
        np.testing.assert_array_equal(trained.modules[0][m]["lora_A"], start.modules[0][m]["lora_A"])
        assert np.abs(trained.modules[0][m]["lora_B"]).max() > 0  # B started at 0
    assert client.last_a_change == 0.0


def test_changed_a_is_caught_after_local_training():
    client = _ffa_clients(n=1)[0]
    client.model.lora_a[client.model.target_modules[0]].requires_grad_(True)  # break the freeze
    with pytest.raises(RuntimeError, match="lora_A changed"):
        client.train_local(_a0())


def test_clients_share_a0_and_ffa_update_is_the_exact_weighted_average():
    clients = _ffa_clients(n=3)
    start = _a0()
    updates, weights = [], []
    for c in clients:
        arrays, n, metrics = c.fit(start.to_ndarrays(), {})
        assert metrics["a_max_abs_change"] == 0.0
        updates.append(c.model.get_adapter())
        weights.append(float(n))
    # corresponding A matrices are identical across clients, and equal to A0
    for u in updates:
        for m, a in _a_of(u).items():
            np.testing.assert_array_equal(a, start.modules[0][m]["lora_A"])
    result = run_round(clients, start, aggregation="ffa")
    exact = exact_average_delta(iter(updates), weights)  # sum_i p_i B_i A0
    p = np.asarray(weights) / sum(weights)
    for m in start.target_modules:
        a0 = start.modules[0][m]["lora_A"].astype(np.float64)
        mean_b = sum(pi * u.modules[0][m]["lora_B"].astype(np.float64) for pi, u in zip(p, updates))
        # (sum_i p_i B_i) A0 == sum_i p_i B_i A0, and the server's output is that matrix
        np.testing.assert_allclose(mean_b @ a0, exact[m], rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(result.adapter.delta_w(m), exact[m], rtol=1e-5, atol=1e-8)
        np.testing.assert_array_equal(result.adapter.modules[0][m]["lora_A"], start.modules[0][m]["lora_A"])


def test_ffa_rejects_clients_that_trained_their_own_a():
    clients = make_real_clients(n=2, dim=DIM, rank=RANK, local_steps=5, seed=SEED)  # A unfrozen
    with pytest.raises(ValueError, match="shared"):
        run_round(clients, _a0(), aggregation="ffa")


def test_freezing_persists_across_rounds_and_loss_falls():
    clients = _ffa_clients(n=3)
    start = _a0()
    results = run_federated(clients, initial_adapter=start, num_rounds=5, aggregation="ffa")
    for r in results:
        for m, a in _a_of(r.adapter).items():
            np.testing.assert_array_equal(a, start.modules[0][m]["lora_A"])
    assert results[-1].mean_loss < results[0].mean_loss


def test_multicluster_federation_accepts_ffa():
    from cluster.clustering import ClusterAssigner
    from cluster.federation import MultiClusterFederation
    from cluster.simulation import make_clustered_clients

    clients, warm = make_clustered_clients(dim=DIM, rank=RANK, local_steps=5, seed=SEED, freeze_a=True)
    start = _a0()
    fed = MultiClusterFederation(clients, ClusterAssigner(warm, mode="static"), start, aggregation="ffa")
    for _ in range(2):
        fed.run_round()
    for adapter in fed.cluster_adapters.values():
        for m, a in _a_of(adapter).items():
            np.testing.assert_array_equal(a, start.modules[0][m]["lora_A"])
