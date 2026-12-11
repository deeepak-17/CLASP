"""Dec 5 (P2): the dynamic re-clustering trigger.

Schedule, static mode, reassignment timing, the decision record (previous and
new assignment, triggering round, accepted / fallback reason) and the handling
of clients whose update cannot be clustered (non-finite, zero, missing).
"""

from __future__ import annotations

import numpy as np
import pytest

from cluster.clustering import ClusterAssigner
from tests.conftest import planted_directions, trained_adapter

WEB, SCI = "web", "sci"


def _clients(n_per=3, noise=0.01, dim=16, rank=8):
    dirs = planted_directions(2, dim=dim, rank=rank)
    ups, truth = {}, {}
    for g, cid in enumerate((WEB, SCI)):
        for i in range(n_per):
            name = f"{cid}-{i}"
            ups[name] = trained_adapter(100 * g + i, dim=dim, rank=rank, direction=dirs[g], noise=noise)
            truth[name] = cid
    return ups, truth


# ---------------------------------------------------------------- schedule


def test_schedule_first_round_and_repeat():
    ups, truth = _clients()
    once = ClusterAssigner(truth, [WEB, SCI], recluster_after_round=2)
    assert once.schedule(5) == [2]
    every = ClusterAssigner(truth, [WEB, SCI], recluster_after_round=2, recluster_every=2)
    assert every.schedule(7) == [2, 4, 6]
    static = ClusterAssigner(truth, [WEB, SCI], mode="static", recluster_after_round=2, recluster_every=1)
    assert static.schedule(5) == []


def test_recluster_after_round_must_be_positive_and_every_non_negative():
    _, truth = _clients()
    with pytest.raises(ValueError):
        ClusterAssigner(truth, [WEB, SCI], recluster_after_round=0)
    with pytest.raises(ValueError):
        ClusterAssigner(truth, [WEB, SCI], recluster_every=-1)


# ---------------------------------------------------------- decision record


def test_accepted_record_carries_previous_and_new_assignment_and_timing():
    ups, truth = _clients()
    warm = dict(truth)
    warm["sci-2"] = WEB
    a = ClusterAssigner(warm, [WEB, SCI], seed=1)
    rec = a.maybe_recluster(2, ups)
    assert rec.status == "accepted" and rec.method == "dynamic"
    assert rec.previous_assignment == warm
    assert rec.assignment == truth
    assert rec.trigger_round == 2  # clustered the updates of round 2 (1-based)
    assert rec.applies_from_round == 3  # first round trained under the new membership
    assert rec.excluded == {}


def test_fallback_record_keeps_previous_assignment_and_says_why():
    ups, truth = _clients()
    a = ClusterAssigner(truth, [WEB, SCI])
    rec = a.maybe_recluster(2, {"web-0": ups["web-0"]})
    assert rec.status == "fallback"
    assert rec.previous_assignment == truth == rec.assignment
    assert rec.reason


def test_initial_record_is_the_warm_start():
    _, truth = _clients()
    a = ClusterAssigner(truth, [WEB, SCI])
    assert a.history[0].status == "initial" and a.history[0].previous_assignment == {}


# ------------------------------------------------------ static mode = fixed


def test_static_mode_is_fixed_even_when_warm_start_is_wrong_on_every_round():
    ups, truth = _clients()
    warm = dict(truth)
    warm["sci-2"] = WEB
    a = ClusterAssigner(warm, [WEB, SCI], mode="static", recluster_every=1)
    for r in range(1, 6):
        assert a.maybe_recluster(r, ups) is None
    assert a.assignment == warm and len(a.history) == 1


# ------------------------------------------------- invalid / missing updates


def _poison(adapter, value):
    layer = adapter.layer_indices[0]
    m = adapter.target_modules[0]
    adapter.modules[layer][m]["lora_B"] = adapter.modules[layer][m]["lora_B"].copy()
    adapter.modules[layer][m]["lora_B"][0, 0] = value
    return adapter


def test_non_finite_update_is_excluded_and_others_still_recluster():
    ups, truth = _clients()
    warm = dict(truth)
    warm["sci-2"] = WEB
    ups["web-1"] = _poison(ups["web-1"], np.nan)
    a = ClusterAssigner(warm, [WEB, SCI], seed=1)
    rec = a.maybe_recluster(2, ups)
    assert rec.status == "accepted", rec.reason
    assert "web-1" in rec.excluded and "non-finite" in rec.excluded["web-1"]
    assert "web-1" not in rec.clients_clustered
    assert a.assignment["web-1"] == WEB  # keeps its cluster, like a dropout
    assert a.assignment["sci-2"] == SCI


def test_zero_update_has_no_direction_and_is_excluded():
    ups, truth = _clients()
    start = ups["sci-0"]
    a = ClusterAssigner(truth, [WEB, SCI])
    # sci-0 returned exactly the adapter it started from => update is zero
    rec = a.maybe_recluster(2, ups, {"sci-0": start})
    assert "sci-0" in rec.excluded and "zero update" in rec.excluded["sci-0"]
    assert rec.status == "accepted"
    assert a.assignment["sci-0"] == SCI


def test_too_many_exclusions_fall_back():
    ups, truth = _clients()
    for name in ("web-0", "web-1", "web-2", "sci-0", "sci-1"):
        ups[name] = _poison(ups[name], np.inf)
    a = ClusterAssigner(truth, [WEB, SCI])
    rec = a.maybe_recluster(2, ups)
    assert rec.status == "fallback" and "only 1 client" in rec.reason
    assert len(rec.excluded) == 5
    assert a.assignment == truth


def test_undersized_cluster_is_rejected():
    ups, truth = _clients()
    warm = dict(truth)
    a = ClusterAssigner(warm, [WEB, SCI], min_cluster_size=2, min_separation=-1.0)
    only = {k: v for k, v in ups.items() if k.startswith(WEB) or k == "sci-0"}
    rec = a.maybe_recluster(2, only)
    assert rec.status == "fallback" and "degenerate" in rec.reason
    assert a.assignment == warm


def test_missing_clients_keep_assignment_and_are_listed():
    ups, truth = _clients()
    present = {k: v for k, v in ups.items() if k != "web-2"}
    a = ClusterAssigner(truth, [WEB, SCI])
    rec = a.maybe_recluster(2, present)
    assert rec.missing == ["web-2"]
    assert a.assignment["web-2"] == WEB


# ------------------------------------- through the federation round driver


def _federation(mode="dynamic", misassign=(), **kw):
    pytest.importorskip("torch")
    from cluster.adapter_format import random_adapter
    from cluster.federation import MultiClusterFederation
    from cluster.simulation import make_clustered_clients

    clients, truth = make_clustered_clients(seed=7, dim=32)
    web, sci = "cluster-web", "cluster-sci"
    warm = dict(truth)
    for cid in misassign:
        warm[cid] = web if truth[cid] == sci else sci
    assigner = ClusterAssigner(warm, [web, sci], mode=mode, seed=0, **kw)
    fed = MultiClusterFederation(clients, assigner, random_adapter(32, 32, seed=0))
    return fed, truth, warm


def test_round_t_is_aggregated_under_the_old_membership_and_move_applies_from_t_plus_1():
    wrong = "cluster-sci/client-2"
    fed, truth, warm = _federation(misassign=[wrong])
    r1, r2, r3 = fed.run(3)
    rec = r2.recluster
    assert rec.status == "accepted" and rec.trigger_round == 2 and rec.applies_from_round == 3
    # round 2: the misassigned client still contributed to its warm-start cluster
    assert wrong in r2.clusters["cluster-web"].contributors
    assert r2.assignment_before == warm and r2.assignment_after == truth
    # round 3: it trains from, and contributes to, the new cluster only
    assert wrong in r3.clusters["cluster-sci"].contributors
    assert wrong not in r3.clusters["cluster-web"].contributors
    assert fed.isolation_violations() == []


def test_repeat_schedule_in_the_round_driver():
    fed, _, _ = _federation(recluster_every=2)
    rounds = fed.run(5)
    triggered = [i + 1 for i, r in enumerate(rounds) if r.recluster is not None]
    assert triggered == fed.assigner.schedule(5) == [2, 4]


def test_static_driver_keeps_membership_for_all_rounds():
    wrong = "cluster-sci/client-2"
    fed, _, warm = _federation(mode="static", misassign=[wrong], recluster_every=1)
    rounds = fed.run(5)
    assert all(r.recluster is None and r.assignment_before == r.assignment_after == warm for r in rounds)


def test_heldout_split_does_not_change_training_data():
    pytest.importorskip("torch")
    import torch

    from cluster.simulation import make_clustered_clients

    plain, _ = make_clustered_clients(seed=3, dim=16)
    held, _ = make_clustered_clients(seed=3, dim=16, heldout_samples=32)
    for cid in plain:
        assert torch.equal(plain[cid].x, held[cid].x) and torch.equal(plain[cid].y, held[cid].y)
        x_h, y_h = held[cid].heldout
        assert x_h.shape == (32, 16) and not torch.equal(x_h[:16], held[cid].x[:16])
    assert not hasattr(plain[next(iter(plain))], "heldout")
