"""Phase III aggregation baselines: naive vs FFA-LoRA vs FLoRA vs SVD-exact (P2)."""

from __future__ import annotations

import numpy as np
import pytest

from cluster.adapter_format import LoRAAdapter, random_adapter
from cluster.aggregation import (
    AGGREGATION_METHODS,
    aggregate,
    aggregate_ffa,
    aggregate_flora,
    exact_average_delta,
)

DIM, RANK = 16, 4


def _client(seed: int, shared_a: bool = False, num_layers: int = 1) -> LoRAAdapter:
    """A trained-looking client: non-zero B and, unless ``shared_a``, its own A."""
    rng = np.random.default_rng(seed)
    adapter = random_adapter(
        DIM, DIM, rank=RANK, num_layers=num_layers, seed=0 if shared_a else seed
    )
    for layer in adapter.layer_indices:
        for m in adapter.target_modules:
            adapter.modules[layer][m]["lora_B"] = rng.normal(scale=0.1, size=(DIM, RANK)).astype(
                np.float32
            )
    return adapter


def _clients(n: int = 3, shared_a: bool = False, num_layers: int = 1) -> list[LoRAAdapter]:
    return [_client(i + 1, shared_a=shared_a, num_layers=num_layers) for i in range(n)]


WEIGHTS = [1.0, 2.0, 3.0]


def test_flora_is_exact_and_stacks_rank():
    clients = _clients(num_layers=2)
    merged, err = aggregate("flora", clients, WEIGHTS)
    assert merged.rank == RANK * len(clients)
    assert merged.scaling == pytest.approx(clients[0].scaling)
    assert err["max_rel_err"] < 1e-5


def test_svd_is_exact_when_rank_covers_the_sum():
    clients = _clients()
    merged, err = aggregate("svd", clients, WEIGHTS, rank=RANK * len(clients))
    assert err["max_rel_err"] < 1e-5


def test_svd_never_worse_than_naive_at_the_same_rank():
    # Eckart-Young: the truncated SVD is the best rank-r approximation of the
    # exact average, and naive's mean(B) @ mean(A) is some other rank-r matrix.
    for n in (2, 3, 6):
        clients = _clients(n)
        w = list(range(1, n + 1))
        _, svd_err = aggregate("svd", clients, w)
        _, naive_err = aggregate("naive", clients, w)
        assert svd_err["max_rel_err"] <= naive_err["max_rel_err"] + 1e-9
        assert naive_err["max_rel_err"] > 0.05  # different A's: naive really is lossy


def test_ffa_is_exact_with_shared_frozen_a():
    clients = _clients(shared_a=True)
    merged, err = aggregate("ffa", clients, WEIGHTS)
    assert err["max_rel_err"] < 1e-5
    np.testing.assert_array_equal(
        merged.modules[0]["q_proj"]["lora_A"], clients[0].modules[0]["q_proj"]["lora_A"]
    )


def test_ffa_equals_naive_when_a_is_shared():
    clients = _clients(shared_a=True)
    ffa, _ = aggregate("ffa", clients, WEIGHTS)
    naive, _ = aggregate("naive", clients, WEIGHTS)
    for m in ffa.target_modules:
        np.testing.assert_allclose(ffa.delta_w(m), naive.delta_w(m), rtol=1e-5, atol=1e-7)


def test_ffa_rejects_clients_with_different_a():
    with pytest.raises(ValueError, match="frozen A"):
        aggregate_ffa(_clients(shared_a=False), WEIGHTS)


def test_flora_matches_exact_average_per_module():
    clients = _clients()
    merged = aggregate_flora(clients, WEIGHTS)
    exact = exact_average_delta(iter(clients), WEIGHTS)
    for m in merged.target_modules:
        np.testing.assert_allclose(merged.delta_w(m), exact[m], rtol=1e-5, atol=1e-7)


def test_unknown_method_and_partial_pairs_are_rejected():
    clients = _clients()
    with pytest.raises(ValueError, match="unknown aggregation method"):
        aggregate("fedavg", clients, WEIGHTS)
    for method in ("ffa", "flora"):
        with pytest.raises(ValueError, match="partial pair"):
            aggregate(method, _clients(shared_a=True), WEIGHTS[:2])


def test_every_listed_method_runs():
    clients = _clients(shared_a=True)
    for method in AGGREGATION_METHODS:
        merged, err = aggregate(method, clients, WEIGHTS)
        merged.validate()
        assert set(err) == {"max_rel_err", "mean_rel_err", "n_modules"}
