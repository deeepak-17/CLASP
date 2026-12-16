"""Tests for the real multi-round driver (real_driver.py), CPU only.

A fake backend stands in for the GPU: it writes PEFT-format residual adapters
(real key names, r = 16, the contract config) whose direction depends on the
client's TRUE group, and evaluation files that name the adapter they scored.
Everything else -- edge.merge.compose, edge.aggregate.aggregate_svd (P2's
cluster.aggregation), cluster.clustering.ClusterAssigner, the checkpoints --
is the production code path.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import real_driver as rd  # noqa: E402
from real_driver import Driver, DriverError, EvalJob, TrainJob  # noqa: E402

LAYERS, DIM, R = 2, 24, 16
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
CFG = {"r": R, "lora_alpha": R, "target_modules": list(MODULES), "peft_type": "LORA",
       "base_model_name_or_path": "deepseek-ai/deepseek-coder-1.3b-base",
       "use_rslora": False, "use_dora": False, "fan_in_fan_out": False, "bias": "none",
       "lora_dropout": 0.0, "task_type": "CAUSAL_LM"}


def key(layer: int, module: str, part: str) -> str:
    return f"base_model.model.model.layers.{layer}.self_attn.{module}.{part}.weight"


def adapter_from(factors) -> dict:
    """{(layer, module): (B [DIM x r], A [r x DIM])} -> PEFT state dict padded to rank R."""
    sd = {}
    for (layer, module), (b, a) in factors.items():
        r = b.shape[1]
        B = np.zeros((DIM, R), np.float32)
        A = np.zeros((R, DIM), np.float32)
        B[:, :r], A[:r, :] = b, a
        sd[key(layer, module, "lora_A")] = torch.from_numpy(A)
        sd[key(layer, module, "lora_B")] = torch.from_numpy(B)
    return sd


def delta_w(adapter_dir: Path) -> np.ndarray:
    from edge.merge import load_adapter, scaling_of

    sd, cfg = load_adapter(adapter_dir)
    s = scaling_of(cfg)
    return np.concatenate([
        (s * sd[key(l, m, "lora_B")].double() @ sd[key(l, m, "lora_A")].double()).numpy().ravel()
        for l in range(LAYERS) for m in MODULES])


def save(path: Path, sd) -> Path:
    from edge.merge import save_adapter

    save_adapter(path, sd, dict(CFG))
    return path


def true_group(client: str) -> str:
    return client.split("/")[0]


GROUP_SEED = {"web": 11, "scientific": 22}


def residual_factors(client: str, round_id: int, seed: int, noise: float = 0.05):
    g = np.random.default_rng(GROUP_SEED[true_group(client)])
    n = np.random.default_rng(int(hashlib.sha256(f"{client}|{round_id}|{seed}".encode())
                                  .hexdigest()[:8], 16))
    out = {}
    for layer in range(LAYERS):
        for module in MODULES:
            b = g.normal(size=(DIM, 2)).astype(np.float32)
            a = g.normal(size=(2, DIM)).astype(np.float32) * 0.1
            nb = n.normal(size=(DIM, 1)).astype(np.float32) * noise
            na = n.normal(size=(1, DIM)).astype(np.float32) * 0.1
            out[(layer, module)] = (np.hstack([b, nb]), np.vstack([a, na]))
    return out


class FakeBackend:
    name = "fake-numpy-v1"

    def __init__(self, fail_on=None, wrong_start=False, tokens=None):
        self.fail_on = fail_on          # (round, client): raise there, once
        self.wrong_start = wrong_start
        self.tokens = tokens or {}
        self.trained = []
        self.evaluated = []

    def train(self, job: TrainJob) -> None:
        if self.fail_on == (job.round_id, job.client):
            self.fail_on = None
            (job.out_dir / "adapter").mkdir(parents=True)   # a half-written attempt
            raise DriverError(f"simulated crash training {job.client}")
        self.trained.append((job.round_id, job.client))
        save(job.out_dir / "adapter", adapter_from(residual_factors(job.client, job.round_id, job.seed)))
        start = job.start_adapter
        if self.wrong_start and start is not None:
            start = Path(str(start).replace("scientific", "web"))
        man = {"client_id": job.client, "seed": job.seed,
               "d3": ({"cluster_adapter": str(start), "alpha": job.settings["cluster_alpha"]}
                      if start is not None else None),
               "optimization": {"chunk_budget": job.settings["max_steps"]},
               "data": {"train": {"n_tokens": self.tokens.get(job.client, 1000)}}}
        (job.out_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")

    def evaluate(self, job: EvalJob) -> None:
        self.evaluated.append(job.round_id)
        for client, adapter in job.served.items():
            r = {"client": client, "round": job.round_id,
                 "adapter_sha256": rd.adapter_sha(adapter),
                 "held_out_loss": float(np.linalg.norm(delta_w(adapter))) if adapter else 0.0}
            (job.out_dir / f"{client.split('/')[-1]}.json").write_text(json.dumps(r))


def config(mode: str, mislabel: bool = True, rounds: int = 5) -> dict:
    cfg = rd.load_arm(mode)
    if mislabel:   # warm start puts numpy in web; its true group is scientific
        cfg["clients"]["scientific/client-numpy"] = "web"
    cfg["rounds"] = rounds
    return cfg


def run(tmp_path: Path, mode: str, backend=None, **kw) -> Driver:
    d = Driver(cfg=kw.pop("cfg", None) or config(mode, **kw), arm=mode,
               out=tmp_path / mode, backend=backend or FakeBackend(), log=lambda m: None)
    d.run()
    return d


# --------------------------------------------------------------------------- #
# configuration matching
# --------------------------------------------------------------------------- #
def test_real_arm_configs_differ_only_in_mode():
    static, dynamic = rd.load_arm("static"), rd.load_arm("dynamic")
    rd.check_arms_matched(static, dynamic)
    assert rd.canonical_sha(rd.matched_config(static)) == rd.canonical_sha(rd.matched_config(dynamic))
    assert static["seed"] == 0 and static["rounds"] == 5 and len(static["clients"]) == 6
    assert static["lora"] == {"r": 16, "alpha": 16, "target_modules": list(MODULES), "dropout": 0.0}
    assert static["local_training"]["max_steps"] == 200
    assert static["aggregation"] == "svd" and static["client_weights"] == "training_tokens"


def test_mismatched_arms_are_refused():
    static, dynamic = rd.load_arm("static"), rd.load_arm("dynamic")
    dynamic["local_training"]["lr"] = 1e-3
    with pytest.raises(DriverError, match="local_training.lr"):
        rd.check_arms_matched(static, dynamic)


def test_driver_refuses_config_mode_that_is_not_its_arm(tmp_path):
    with pytest.raises(DriverError, match="mode"):
        Driver(cfg=config("static"), arm="dynamic", out=tmp_path, backend=FakeBackend())


def test_local_seed_is_per_round_and_shared_by_clients():
    cfg = config("static")
    assert [rd.local_seed(cfg, t) for t in range(1, 6)] == [0, 1, 2, 3, 4]


# --------------------------------------------------------------------------- #
# cross-round composition
# --------------------------------------------------------------------------- #
def _low_rank(seed: int, r: int):
    g = np.random.default_rng(seed)
    return {(l, m): (g.normal(size=(DIM, r)).astype(np.float32),
                     g.normal(size=(r, DIM)).astype(np.float32))
            for l in range(LAYERS) for m in MODULES}


def test_fold_keeps_previous_learning_once_and_adds_each_update_once(tmp_path):
    # ranks 8 + 4 + 4 = 16 <= r: the truncation is exact, so the rule is visible exactly
    start = save(tmp_path / "C0", adapter_from(_low_rank(1, 8)))
    d1 = save(tmp_path / "d1", adapter_from(_low_rank(2, 4)))
    d2 = save(tmp_path / "d2", adapter_from(_low_rank(3, 4)))
    stats = rd.fold_round(start, [d1, d2], [300.0, 100.0], R, tmp_path / "C1")
    want = delta_w(start) + 0.75 * delta_w(d1) + 0.25 * delta_w(d2)
    np.testing.assert_allclose(delta_w(tmp_path / "C1"), want, rtol=1e-4, atol=1e-4)
    assert stats["weights_normalized"] == [0.75, 0.25]
    assert stats["start_sha256"] == rd.adapter_sha(start)


def test_fold_with_zero_updates_returns_the_previous_cluster_unchanged(tmp_path):
    start = save(tmp_path / "C0", adapter_from(_low_rank(1, 8)))
    zero = save(tmp_path / "z", adapter_from({k: (np.zeros((DIM, 1), np.float32),
                                                  np.zeros((1, DIM), np.float32))
                                              for k in _low_rank(0, 1)}))
    rd.fold_round(start, [zero, zero, zero], [1.0, 2.0, 3.0], R, tmp_path / "C1")
    np.testing.assert_allclose(delta_w(tmp_path / "C1"), delta_w(start), rtol=1e-4, atol=1e-4)


def test_fold_from_zero_start_is_the_weighted_svd_of_the_residuals(tmp_path):
    d1 = save(tmp_path / "d1", adapter_from(_low_rank(2, 6)))
    d2 = save(tmp_path / "d2", adapter_from(_low_rank(3, 6)))
    rd.fold_round(None, [d1, d2], [1.0, 1.0], R, tmp_path / "C1")
    np.testing.assert_allclose(delta_w(tmp_path / "C1"), 0.5 * delta_w(d1) + 0.5 * delta_w(d2),
                               rtol=1e-4, atol=1e-4)


def test_fold_truncation_is_the_best_rank_r_approximation(tmp_path):
    start = save(tmp_path / "C0", adapter_from(_low_rank(1, 16)))
    ds = [save(tmp_path / f"d{i}", adapter_from(_low_rank(10 + i, 16))) for i in range(3)]
    rd.fold_round(start, ds, [1.0, 1.0, 2.0], R, tmp_path / "C1")
    target = delta_w(start) + 0.25 * delta_w(ds[0]) + 0.25 * delta_w(ds[1]) + 0.5 * delta_w(ds[2])
    got = delta_w(tmp_path / "C1")
    size = DIM * DIM
    for i in range(LAYERS * len(MODULES)):
        m = target[i * size:(i + 1) * size].reshape(DIM, DIM)
        u, s, vt = np.linalg.svd(m)
        best = (u[:, :R] * s[:R]) @ vt[:R]
        np.testing.assert_allclose(got[i * size:(i + 1) * size].reshape(DIM, DIM), best,
                                   rtol=1e-3, atol=1e-3)


def test_fold_uses_claps_residual_step_and_matches_the_compose_route(tmp_path):
    """accumulate_svd_lowrank(alpha=1) == SVD_r(sum_k w_k (C + d_k)) built with edge.merge."""
    from edge.aggregate import aggregate_svd
    from edge.merge import compose, load_adapter

    start = save(tmp_path / "C0", adapter_from(_low_rank(1, 16)))
    ds = [save(tmp_path / f"d{i}", adapter_from(_low_rank(20 + i, 16))) for i in range(3)]
    w = [120.0, 300.0, 580.0]
    stats = rd.fold_round(start, ds, w, R, tmp_path / "C1")
    assert stats["aggregator"].startswith("cluster.aggregation.accumulate_svd_lowrank")
    s_sd, s_cfg = load_adapter(start)
    full = [compose([(s_sd, s_cfg, 1.0), load_adapter(d) + (1.0,)], prune_zero=False) for d in ds]
    sd, cfg, _ = aggregate_svd(full, w, rank=R)
    save(tmp_path / "ref", sd)
    np.testing.assert_allclose(delta_w(tmp_path / "C1"), delta_w(tmp_path / "ref"),
                               rtol=1e-3, atol=1e-3)


def test_fold_rejects_an_incompatible_adapter(tmp_path):
    from edge.merge import save_adapter

    start = save(tmp_path / "C0", adapter_from(_low_rank(1, 4)))
    bad = tmp_path / "bad"
    save_adapter(bad, adapter_from(_low_rank(2, 4)), dict(CFG, base_model_name_or_path="other/model"))
    with pytest.raises(ValueError, match="base model"):
        rd.fold_round(start, [bad], [1.0], R, tmp_path / "C1")


# --------------------------------------------------------------------------- #
# scheduling, membership, isolation
# --------------------------------------------------------------------------- #
def _done(d: Driver, t: int, step: str) -> dict:
    return rd.read_json(d.rdir(t) / step / "DONE.json")


def test_static_arm_never_reclusters(tmp_path):
    d = run(tmp_path, "static")
    for t in range(1, 6):
        rec = _done(d, t, "recluster")
        assert rec["decision"] == "static_mode" and not rec["due"] and rec["moved"] == {}
        assert rec["assignment_after"] == d.cfg["clients"]
    assert d.isolation_violations() == []


def test_dynamic_arm_schedule_aggregation_order_and_reassignment(tmp_path):
    d = run(tmp_path, "dynamic")
    numpy_ = "scientific/client-numpy"
    assert _done(d, 1, "recluster")["decision"] == "not_due"
    r2 = _done(d, 2, "recluster")
    assert r2["due"] and r2["schedule"] == [2]
    assert r2["decision"] == "accepted", r2["reason"]
    assert r2["moved"] == {numpy_: ["web", "scientific"]}
    # round 2 was aggregated under the OLD membership
    assert numpy_ in _done(d, 2, "aggregate")["clusters"]["web"]["contributors"]
    # ... and the new membership applies from round 3: numpy trains on C_2[scientific]
    tr3 = rd.read_json(d.train_dir(3, numpy_) / "DONE.json")
    assert tr3["cluster"] == "scientific"
    assert tr3["start_sha256"] == rd.adapter_sha(d.cluster_adapter_after(2, "scientific"))
    assert numpy_ in _done(d, 3, "aggregate")["clusters"]["scientific"]["contributors"]
    # after round 2 numpy is served (and evaluated on) the scientific adapter
    ev = rd.read_json(d.rdir(2) / "eval" / "client-numpy.json")
    assert ev["adapter_sha256"] == rd.adapter_sha(d.cluster_adapter_after(2, "scientific"))
    for t in (3, 4, 5):
        assert _done(d, t, "recluster")["decision"] == "not_due"
    assert d.isolation_violations() == []


def test_arms_start_identically_and_share_nothing(tmp_path):
    s = run(tmp_path, "static")
    dy = run(tmp_path, "dynamic")
    assert s.out != dy.out
    for t in (1, 2):      # identical until the first trigger takes effect
        for c in s.cluster_ids:
            assert (_done(s, t, "aggregate")["clusters"][c]["sha256"]
                    == _done(dy, t, "aggregate")["clusters"][c]["sha256"])
    assert (_done(s, 3, "aggregate")["clusters"]["web"]["sha256"]
            != _done(dy, 3, "aggregate")["clusters"]["web"]["sha256"])
    ids = [rd.read_json(x.out / "run_identity.json") for x in (s, dy)]
    assert ids[0]["matched_config_sha256"] == ids[1]["matched_config_sha256"]
    assert ids[0]["config_sha256"] != ids[1]["config_sha256"]


def test_dynamic_equals_static_when_warm_start_is_already_right(tmp_path):
    s = run(tmp_path, "static", mislabel=False)
    dy = run(tmp_path, "dynamic", mislabel=False)
    assert _done(dy, 2, "recluster")["moved"] == {}
    for t in range(1, 6):
        for c in s.cluster_ids:
            assert (_done(s, t, "aggregate")["clusters"][c]["sha256"]
                    == _done(dy, t, "aggregate")["clusters"][c]["sha256"])


def test_weights_are_training_tokens_within_the_cluster(tmp_path):
    tokens = {"web/client-flask": 100, "web/client-requests": 300, "web/client-werkzeug": 600}
    d = run(tmp_path, "static", backend=FakeBackend(tokens=tokens), mislabel=False, rounds=1)
    web = _done(d, 1, "aggregate")["clusters"]["web"]
    assert web["contributors"] == sorted(tokens)
    assert web["weights_normalized"] == [0.1, 0.3, 0.6]


def test_isolation_check_detects_a_wrong_delivery(tmp_path):
    d = run(tmp_path, "dynamic")
    p = d.rdir(3) / "deliver" / "DONE.json"
    rec = rd.read_json(p)
    rec["delivered"]["scientific/client-numpy"]["cluster"] = "web"
    rd.write_json(p, rec)
    assert any("client-numpy" in v for v in d.isolation_violations())


def test_training_on_the_wrong_cluster_adapter_is_an_explicit_error(tmp_path):
    with pytest.raises(DriverError, match="trained on"):
        run(tmp_path, "static", backend=FakeBackend(wrong_start=True), mislabel=False)


def test_backend_that_writes_nothing_is_an_explicit_error(tmp_path):
    class Silent(FakeBackend):
        def train(self, job):
            pass

    with pytest.raises(DriverError, match="wrote no adapter"):
        run(tmp_path, "static", backend=Silent())


# --------------------------------------------------------------------------- #
# checkpoint / resume
# --------------------------------------------------------------------------- #
def test_resume_after_a_crash_repeats_no_completed_work(tmp_path):
    crash = FakeBackend(fail_on=(3, "web/client-requests"))
    d = Driver(cfg=config("dynamic"), arm="dynamic", out=tmp_path / "dynamic",
               backend=crash, log=lambda m: None)
    with pytest.raises(DriverError, match="simulated crash"):
        d.run()
    done_before = list(crash.trained)
    assert (3, "web/client-flask") in done_before and (3, "web/client-requests") not in done_before

    again = FakeBackend()
    d2 = Driver(cfg=config("dynamic"), arm="dynamic", out=tmp_path / "dynamic",
                backend=again, log=lambda m: None)
    d2.run()
    # nothing finished before the crash is trained or evaluated again
    assert not set(done_before) & set(again.trained)
    assert again.trained[0] == (3, "web/client-requests")
    assert again.evaluated == [3, 4, 5]
    # and the result equals an uninterrupted run
    ref = run(tmp_path / "ref", "dynamic")
    for t in range(1, 6):
        for c in ref.cluster_ids:
            assert (_done(d2, t, "aggregate")["clusters"][c]["sha256"]
                    == _done(ref, t, "aggregate")["clusters"][c]["sha256"])


def test_completed_run_resumes_as_a_no_op(tmp_path):
    run(tmp_path, "static", rounds=2)
    again = FakeBackend()
    run(tmp_path, "static", backend=again, rounds=2)
    assert again.trained == [] and again.evaluated == []


def test_out_dir_of_another_arm_is_refused(tmp_path):
    run(tmp_path, "static", rounds=1)
    d = Driver(cfg=config("dynamic", rounds=1), arm="dynamic", out=tmp_path / "static",
               backend=FakeBackend(), log=lambda m: None)
    with pytest.raises(DriverError, match="different run"):
        d.run()


def test_changed_delivered_adapter_is_detected_on_resume(tmp_path):
    d = run(tmp_path, "static", rounds=2)
    shutil.rmtree(d.rdir(2) / "eval")           # force round 2 to be revisited
    target = d.cluster_dir(2, "web") / "adapter_model.safetensors"
    target.write_bytes(target.read_bytes() + b"\0")
    with pytest.raises(DriverError, match="changed on disk"):
        run(tmp_path, "static", rounds=2)


# --------------------------------------------------------------------------- #
# repeat seeds (Dec 14)
# --------------------------------------------------------------------------- #
def test_seed0_config_is_unchanged_and_matches_saved_identity():
    for arm in ("static", "dynamic"):
        cfg = rd.load_arm(arm)
        assert rd.config_for_seed(cfg, 0) == cfg
        ident = HERE / "results" / "real" / arm / "run_identity.json"
        if ident.exists():   # the completed seed-0 run keeps its identity
            assert rd.read_json(ident)["config_sha256"] == rd.canonical_sha(rd.config_for_seed(cfg, 0))


def test_seed1_differs_only_in_seed_fields_and_arms_stay_matched():
    s0, d0 = rd.load_arm("static"), rd.load_arm("dynamic")
    s1, d1 = rd.config_for_seed(s0, 1), rd.config_for_seed(d0, 1)
    rd.check_arms_matched(s1, d1)
    rd.check_seed_matched(s0, s1)
    rd.check_seed_matched(d0, d1)
    assert rd.config_diff(s0, s1) == sorted(rd.SEED_FIELDS)
    assert s1["seed"] == 1 and s1["clustering"]["kmeans_seed"] == 1
    assert s1["eval_settings"]["seed"] == s0["eval_settings"]["seed"] == 0
    assert rd.canonical_sha(s1) != rd.canonical_sha(s0)


def test_repeat_seeds_never_reuse_a_training_seed():
    s0 = rd.load_arm("static")
    seen = {}
    for run in (0, 1, 2):
        for t, s in enumerate(rd.training_seeds(rd.config_for_seed(s0, run)), start=1):
            assert s not in seen, f"run {run} round {t} reuses {seen[s]}"
            seen[s] = (run, t)
    assert rd.training_seeds(s0) == [0, 1, 2, 3, 4]
    assert rd.training_seeds(rd.config_for_seed(s0, 1)) == [100, 101, 102, 103, 104]


def test_seed_check_rejects_other_changes():
    s0 = rd.load_arm("static")
    bad = rd.config_for_seed(s0, 1)
    bad["local_training"]["max_steps"] = 100
    with pytest.raises(DriverError):
        rd.check_seed_matched(s0, bad)
    with pytest.raises(DriverError):
        rd.config_for_seed(rd.config_for_seed(s0, 1), 2)   # input must be the seed-0 config


def test_packages_come_from_this_repository():
    origins = rd.check_package_origins()          # conftest pinned the repo's packages
    assert all(str(rd.REPO) in v for v in origins.values()), origins
