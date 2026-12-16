"""Multi-round driver for the REAL static-vs-dynamic clustering run (P2, Dec 10).

This module holds the orchestration only: membership, scheduling, cross-round
composition, per-cluster aggregation, re-clustering, redistribution, isolation
checks and checkpoint/resume. The GPU work (local training, held-out
evaluation) sits behind a small ``Backend`` interface, so the same code drives
the real code model (``run_real.py``'s subprocess backend, which calls
``edge.train_client`` and ``real_eval_worker.py``) and a fake numpy backend in
the tests.

Cross-round composition rule (fixed here, Dec 10)
-------------------------------------------------
Rounds are counted from 1. ``C_t[c]`` is cluster ``c``'s adapter after round
``t``; ``C_0[c] = 0`` (no cluster layer) for every cluster in both arms.

1. Membership ``M_t`` is the assignment at the START of round ``t``.
2. Client ``k`` in cluster ``c = M_t(k)`` trains a FRESH rank-16 residual
   ``d_k`` on the frozen model ``base + 1.0 * C_{t-1}[c]`` (D3 with the
   cluster layer at full weight, so the frozen layer is exactly the model the
   client was sent). Its local seed is ``local_training.seed + t - 1``, so
   every client starts round ``t`` from the same initialization and each round
   draws a different slice of blocks.
3. Cluster ``c`` aggregates the clients of ``M_t`` only:

       C_t[c] = SVD_16( sum_k w_k * (C_{t-1}[c] + d_k) ),  sum_k w_k = 1
              = SVD_16( C_{t-1}[c] + sum_k w_k * d_k )

   ``C_{t-1}[c] + d_k`` is the client's full adapter (``edge.merge.compose``,
   rank 32); the weighted SVD is ``edge.aggregate.aggregate_svd``, i.e. P2's
   ``cluster.aggregation.aggregate_svd_lowrank``. This is the same rule as
   ``cluster.federation.MultiClusterFederation`` (a client returns start +
   update, the cluster averages the returned adapters): the previous cluster
   adapter is counted exactly once because the weights sum to 1, each
   residual is counted once, and only the rank-16 truncation is lost.
   Weights are the clients' training tokens, normalized within the cluster.
4. Re-clustering (dynamic arm, when due) clusters the round-``t`` residuals
   ``d_k`` -- exactly "delta_W(adapter returned) - delta_W(adapter the client
   started from)" -- with ``cluster.clustering.ClusterAssigner``. Round ``t``
   is already aggregated under ``M_t``; an accepted result is ``M_{t+1}``.
5. Redistribution: client ``k`` receives ``C_t[M_{t+1}(k)]``; that is the
   adapter it trains on in round ``t + 1`` and the model it is evaluated with
   after round ``t``.

A cluster with no members in round ``t`` keeps ``C_{t-1}[c]`` unchanged.

Checkpoints: every step writes its outputs and then a ``DONE.json`` marker
(with sha256 fingerprints) atomically. A step with a marker is never redone; a
step directory without a marker is a crashed attempt and is removed and redone.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# This repository's own packages. The shared .venv's editable installs can point
# at another checkout (on Dec 14 edge/contracts/evaluation were re-installed from
# a teammate's worktree on another branch); the experiment must run the code in
# THIS repository, the code seed 0 ran with. run_real.py and the tests put these
# first on sys.path and on the children's PYTHONPATH.
REPO_PACKAGE_SRC = [REPO / "services" / "edge" / "src", REPO / "contracts" / "src",
                    REPO / "services" / "evaluation" / "src", REPO / "services" / "cluster" / "src"]


def pin_repo_packages(env: Optional[dict] = None) -> dict:
    """Prepend REPO_PACKAGE_SRC to sys.path (this process) and return ``env`` with
    PYTHONPATH set the same way (for child processes)."""
    import sys

    paths = [str(p) for p in REPO_PACKAGE_SRC]
    for p in reversed(paths):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    env = dict(os.environ if env is None else env)
    rest = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p not in paths]
    env["PYTHONPATH"] = os.pathsep.join(paths + rest)
    return env


def package_origins() -> Dict[str, str]:
    """Where edge / cluster / contracts / evaluation are imported from (logged)."""
    import importlib

    out = {}
    for name in ("edge", "cluster", "contracts", "evaluation"):
        try:
            out[name] = str(Path(importlib.import_module(name).__file__).resolve().parent)
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden
            out[name] = f"import failed: {exc}"
    return out


def check_package_origins() -> Dict[str, str]:
    origins = package_origins()
    wrong = {k: v for k, v in origins.items()
             if not Path(v).is_absolute() or not str(Path(v)).startswith(str(REPO))}
    if wrong:
        raise DriverError(f"packages imported from outside {REPO}: {wrong}")
    return origins


CLUSTER_ALPHA = 1.0
RULE_ID = "d3-residual-fold-v1: C_t = SVD_r(sum_k w_k (C_{t-1} + d_k)), sum w = 1"


class DriverError(RuntimeError):
    """A protocol violation or failed step. Never swallowed: the run stops."""


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
def load_arm(name: str, config_dir: Path = HERE / "configs") -> dict:
    """``configs/<name>.yaml`` merged over its ``include`` (one level deep)."""
    arm = yaml.safe_load((config_dir / f"{name}.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((config_dir / arm.pop("include")).read_text(encoding="utf-8"))
    for key, val in arm.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **val}
        else:
            base[key] = val
    return base


def config_diff(a, b, path: str = "") -> List[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: List[str] = []
        for k in sorted(set(a) | set(b)):
            out += config_diff(a.get(k), b.get(k), f"{path}.{k}" if path else k)
        return out
    return [] if a == b else [path]


def canonical_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def matched_config(cfg: dict) -> dict:
    """The config with the one field the arms may differ in removed."""
    out = copy.deepcopy(cfg)
    out.get("clustering", {}).pop("mode", None)
    return out


def check_arms_matched(static: dict, dynamic: dict) -> None:
    differ = config_diff(static, dynamic)
    if differ != ["clustering.mode"]:
        raise DriverError(f"static and dynamic configs must differ only in clustering.mode; "
                          f"they differ in {differ}")
    if static["clustering"]["mode"] != "static" or dynamic["clustering"]["mode"] != "dynamic":
        raise DriverError("arm files are mislabelled: static.yaml must say mode static, "
                          "dynamic.yaml mode dynamic")


def local_seed(cfg: dict, round_id: int) -> int:
    return int(cfg["local_training"]["seed"]) + round_id - 1


# --------------------------------------------------------------------------- #
# repeat seeds (P2, Dec 14)
# --------------------------------------------------------------------------- #
# Seed policy for repeats of the experiment (run seed s = 0, 1, 2):
#
# * training (LoRA init + block sampling, edge.train_client set_determinism and
#   random.Random(seed)): local_training.seed = LOCAL_SEED_STRIDE * s, so round
#   t trains with seed STRIDE * s + t - 1. With a stride of 100 no round of run
#   s reuses a training seed of run s' != s (5 rounds << 100). The naive choice
#   local_training.seed = s would give run 1 the seeds 1..5, i.e. the same LoRA
#   init and block draws as run 0's rounds 2..5, and understate seed variance.
# * clustering: clustering.kmeans_seed = s (the k-means initialisation used
#   when the dynamic arm's re-clustering is due).
# * evaluation: eval_settings.seed stays 0. Evaluation is greedy and its
#   examples are chosen by stride, not by seed, so every run seed scores the
#   identical held-out examples (checked by examples_sha256) and the arms and
#   seeds can be paired example by example.
# * everything else (data, held-out split, initial membership, base model,
#   rank, local budget, aggregation, evaluation settings) is unchanged.
#
# Run seed 0 is the configuration on disk, returned unchanged, so the seed-0
# run identity (config_sha256) is not altered.
LOCAL_SEED_STRIDE = 100
SEED_FIELDS = ["clustering.kmeans_seed", "local_training.seed", "seed"]


def config_for_seed(cfg: dict, run_seed: int) -> dict:
    """The arm config for repeat ``run_seed`` under the seed policy above."""
    run_seed = int(run_seed)
    if run_seed < 0:
        raise DriverError(f"run seed must be >= 0, got {run_seed}")
    out = copy.deepcopy(cfg)
    if run_seed == 0:
        return out
    if int(cfg.get("seed", -1)) != 0 or int(cfg["local_training"]["seed"]) != 0:
        raise DriverError("config_for_seed expects the seed-0 config as its input")
    out["seed"] = run_seed
    out["local_training"]["seed"] = LOCAL_SEED_STRIDE * run_seed
    out["clustering"]["kmeans_seed"] = run_seed
    return out


def check_seed_matched(seed0: dict, other: dict) -> None:
    """A repeat may differ from the seed-0 config only in the seed fields."""
    differ = config_diff(seed0, other)
    if "clustering.mode" in differ:
        raise DriverError("seed check compares the same arm only")
    if not set(differ) <= set(SEED_FIELDS):
        raise DriverError(f"seed repeat differs from seed 0 outside the seed fields: {differ}")


def training_seeds(cfg: dict, rounds: Optional[int] = None) -> List[int]:
    return [local_seed(cfg, t) for t in range(1, int(rounds or cfg["rounds"]) + 1)]


# --------------------------------------------------------------------------- #
# small file helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def adapter_sha(adapter_dir: Optional[Path]) -> Optional[str]:
    if adapter_dir is None:
        return None
    return sha256_file(Path(adapter_dir) / "adapter_model.safetensors")


def write_json(path: Path, obj) -> None:
    """Atomic: write to a temp file, then rename over the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def short(client: str) -> str:
    return client.split("/")[-1]


# --------------------------------------------------------------------------- #
# backend interface
# --------------------------------------------------------------------------- #
@dataclass
class TrainJob:
    client: str
    round_id: int
    seed: int
    cluster: str                      # cluster the client belongs to this round
    start_adapter: Optional[Path]     # C_{t-1}[cluster] or None (C_0 = 0)
    out_dir: Path                     # the backend writes adapter/ and manifest.json here
    settings: dict


@dataclass
class EvalJob:
    round_id: int
    served: Dict[str, Optional[Path]]  # client -> cluster adapter it is served (None = base)
    out_dir: Path                      # the backend writes <client-name>.json here
    settings: dict


class Backend(Protocol):
    name: str

    def train(self, job: TrainJob) -> None: ...

    def evaluate(self, job: EvalJob) -> None: ...


# --------------------------------------------------------------------------- #
# composition + aggregation (pure CPU; edge.merge / edge.aggregate / cluster)
# --------------------------------------------------------------------------- #
def fold_round(start: Optional[Path], residuals: List[Path], weights: List[float],
               rank: int, out_dir: Path) -> dict:
    """``C_t = SVD_rank(C_{t-1} + sum_k w_k d_k)``; writes the adapter, returns stats.

    Computed by CLASP's own aggregation code, not re-derived here:

    * ``C_{t-1} = 0`` (round 1): ``edge.aggregate.aggregate_svd`` ->
      ``cluster.aggregation.aggregate_svd_lowrank`` over the residuals;
    * otherwise ``cluster.aggregation.accumulate_svd_lowrank(start, residuals,
      weights, alpha=1.0)`` -- the server step over D3 residuals,
      ``dW_new = dW_start + (1/alpha) sum_k w_k dW(R_k)`` (paper Eq. residual).

    With ``sum_k w_k = 1`` both equal ``SVD_rank(sum_k w_k (C_{t-1} + d_k))``,
    which the tests check against an independent ``edge.merge.compose`` route.
    """
    from edge.aggregate import (aggregate_svd, exact_average_error, from_cluster_adapter,
                                normalize_weights, to_cluster_adapter, _aggregated_cfg,
                                _key_map)
    from edge.merge import CONTRACT_HYPERPARAMS, load_adapter, save_adapter, \
        validate_compatibility

    if not residuals:
        raise DriverError("fold_round needs at least one residual")
    if len(residuals) != len(weights):
        raise DriverError("one weight per residual")
    deltas = [load_adapter(p) for p in residuals]
    names = [str(p) for p in residuals]
    cfgs = [c for _, c in deltas]
    start_ad = load_adapter(start) if start is not None else None
    if start_ad is not None:
        cfgs = [start_ad[1]] + cfgs
        names = [f"start:{start}"] + names
    compat = validate_compatibility(cfgs, names, contract=CONTRACT_HYPERPARAMS)
    if start_ad is None:
        sd, cfg, stats = aggregate_svd(deltas, weights, rank=rank)
        extra = {"aggregator": "cluster.aggregation.aggregate_svd_lowrank (via edge.aggregate)",
                 "vs_exact_weighted_sum": exact_average_error(deltas, weights, sd, cfg)}
    else:
        from cluster.aggregation import accumulate_svd_lowrank

        merged, errors = accumulate_svd_lowrank(
            to_cluster_adapter(*start_ad), [to_cluster_adapter(s, c) for s, c in deltas],
            list(weights), alpha=CLUSTER_ALPHA, rank=rank)
        sd = from_cluster_adapter(merged, _key_map([start_ad, *deltas]))
        cfg = _aggregated_cfg(start_ad[1], rank)
        vals = list(errors.values())
        stats = {"n_modules": len(errors), "rank": rank,
                 "reconstruction_error_mean": round(sum(vals) / len(vals), 6) if vals else 0.0,
                 "reconstruction_error_max": round(max(vals), 6) if vals else 0.0}
        extra = {"aggregator": "cluster.aggregation.accumulate_svd_lowrank (alpha 1.0)"}
    save_adapter(out_dir, sd, cfg)
    return {"rule": RULE_ID, "start": str(start) if start else None,
            "start_sha256": adapter_sha(start), "weights_raw": list(weights),
            "weights_normalized": normalize_weights(weights), **stats, **extra,
            "compatibility": compat, "sha256": adapter_sha(out_dir)}


def residual_as_cluster_adapter(adapter_dir: Path):
    """A PEFT residual -> ``cluster.adapter_format.LoRAAdapter`` (scaling folded)."""
    from edge.aggregate import to_cluster_adapter
    from edge.merge import load_adapter

    sd, cfg = load_adapter(adapter_dir)
    return to_cluster_adapter(sd, cfg)


def make_assigner(cfg: dict):
    from cluster.clustering import ClusterAssigner

    cl = cfg["clustering"]
    return ClusterAssigner(
        warm_start=dict(cfg["clients"]), cluster_ids=list(cfg["cluster_ids"]), k=cl["k"],
        recluster_after_round=cl["recluster_after_round"],
        recluster_every=cl["recluster_every"], mode=cl["mode"],
        min_cluster_size=cl["min_cluster_size"], min_separation=cl["min_separation"],
        seed=cl["kmeans_seed"])


# --------------------------------------------------------------------------- #
# the driver
# --------------------------------------------------------------------------- #
@dataclass
class Driver:
    cfg: dict
    arm: str
    out: Path
    backend: Backend
    log: Callable[[str], None] = print
    rounds: Optional[int] = None
    events: List[str] = field(default_factory=list)   # what ran (tests read this)

    def __post_init__(self) -> None:
        self.out = Path(self.out)
        if self.cfg["clustering"]["mode"] != self.arm:
            raise DriverError(f"arm {self.arm!r} but config says mode "
                              f"{self.cfg['clustering']['mode']!r}")
        self.rounds = int(self.rounds or self.cfg["rounds"])
        self.clients = sorted(self.cfg["clients"])
        self.cluster_ids = list(self.cfg["cluster_ids"])
        self.rank = int(self.cfg["lora"]["r"])
        if self.cfg.get("aggregation") != "svd":
            raise DriverError(f"aggregation {self.cfg.get('aggregation')!r} is not the "
                              f"configured svd")
        if self.cfg.get("client_weights") != "training_tokens":
            raise DriverError("client_weights must be training_tokens")

    # ---- run identity ---------------------------------------------------
    def _claim_out_dir(self) -> None:
        ident = {"arm": self.arm, "config": self.cfg,
                 "config_sha256": canonical_sha(self.cfg),
                 "matched_config_sha256": canonical_sha(matched_config(self.cfg)),
                 "rounds": self.rounds, "backend": self.backend.name,
                 "composition_rule": RULE_ID, "cluster_alpha": CLUSTER_ALPHA}
        path = self.out / "run_identity.json"
        if path.exists():
            have = read_json(path)
            keys = ("arm", "config_sha256", "rounds", "backend", "composition_rule")
            if any(have.get(k) != ident[k] for k in keys):
                raise DriverError(
                    f"{self.out} holds a different run ({ {k: have.get(k) for k in keys} }); "
                    "refusing to mix experiment state. Use a fresh --out.")
            self.log(f"resuming {self.arm} in {self.out}")
            return
        self.out.mkdir(parents=True, exist_ok=True)
        ident["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json(path, ident)

    # ---- paths ----------------------------------------------------------
    def rdir(self, t: int) -> Path:
        return self.out / f"round_{t}"

    def cluster_dir(self, t: int, c: str) -> Path:
        return self.rdir(t) / "clusters" / c

    def train_dir(self, t: int, client: str) -> Path:
        return self.rdir(t) / "train" / short(client)

    # ---- step markers ----------------------------------------------------
    @staticmethod
    def done(d: Path) -> Optional[dict]:
        m = d / "DONE.json"
        return read_json(m) if m.exists() else None

    def _fresh(self, d: Path, what: str) -> None:
        if d.exists():
            self.log(f"  {what}: removing incomplete attempt {d}")
            shutil.rmtree(d)
        d.mkdir(parents=True)

    # ---- state -----------------------------------------------------------
    def membership_at_start(self, t: int) -> Dict[str, str]:
        if t == 1:
            return dict(self.cfg["clients"])
        rec = self.done(self.rdir(t - 1) / "recluster")
        if rec is None:
            raise DriverError(f"round {t - 1} has no completed re-clustering step")
        return dict(rec["assignment_after"])

    def cluster_adapter_after(self, t: int, c: str) -> Optional[Path]:
        """``C_t[c]`` (``None`` = the zero adapter C_0)."""
        if t == 0:
            return None
        agg = self.done(self.rdir(t) / "aggregate")
        if agg is None:
            raise DriverError(f"round {t} aggregation not complete")
        rel = agg["clusters"][c]["adapter"]
        return None if rel is None else self.out / rel

    # ---- steps -----------------------------------------------------------
    def train_step(self, t: int, members: Dict[str, str]) -> None:
        for client in self.clients:
            d = self.train_dir(t, client)
            if self.done(d):
                self.log(f"  train {client}: done (checkpoint)")
                continue
            c = members[client]
            start = self.cluster_adapter_after(t - 1, c)
            self._fresh(d, f"train {client}")
            job = TrainJob(client=client, round_id=t, seed=local_seed(self.cfg, t),
                           cluster=c, start_adapter=start, out_dir=d,
                           settings=self.train_settings())
            self.log(f"  train {client} in {c} on "
                     f"{'base + C_%d[%s]' % (t - 1, c) if start else 'base (C_0 = 0)'}")
            t0 = time.time()
            self.events.append(f"train:{t}:{client}")
            self.backend.train(job)
            wall = round(time.time() - t0, 1)
            self._verify_trained(job)
            man = read_json(d / "manifest.json")
            write_json(d / "DONE.json", {
                "client": client, "round": t, "cluster": c, "seed": job.seed,
                "start_adapter": None if start is None else str(start.relative_to(self.out)),
                "start_sha256": adapter_sha(start),
                "adapter": str((d / "adapter").relative_to(self.out)),
                "adapter_sha256": adapter_sha(d / "adapter"),
                "training_tokens": int(man["data"]["train"]["n_tokens"]),
                "wall_seconds": wall})

    def train_settings(self) -> dict:
        lt = self.cfg["local_training"]
        return {"max_steps": int(lt["max_steps"]), "seq_len": int(lt["seq_len"]),
                "lr": float(lt["lr"]), "fedprox_mu": float(lt["fedprox_mu"]),
                "cluster_alpha": CLUSTER_ALPHA, "base_model": self.cfg["base_model"],
                "lora": dict(self.cfg["lora"])}

    def _verify_trained(self, job: TrainJob) -> None:
        from edge.merge import CONTRACT_HYPERPARAMS, validate_compatibility

        ad = job.out_dir / "adapter"
        man_p = job.out_dir / "manifest.json"
        if not (ad / "adapter_model.safetensors").exists() or not man_p.exists():
            raise DriverError(f"{job.client} round {job.round_id}: backend wrote no "
                              f"adapter/manifest in {job.out_dir}")
        man = read_json(man_p)
        if man.get("client_id") != job.client:
            raise DriverError(f"{job.out_dir}: manifest is for {man.get('client_id')!r}, "
                              f"not {job.client!r}")
        if man.get("seed") != job.seed:
            raise DriverError(f"{job.client}: trained with seed {man.get('seed')}, "
                              f"expected {job.seed}")
        d3 = man.get("d3")
        if job.start_adapter is None:
            if d3:
                raise DriverError(f"{job.client}: round {job.round_id} expected training "
                                  f"on the bare base, manifest shows a cluster layer")
        else:
            if not d3 or Path(d3["cluster_adapter"]).resolve() != Path(job.start_adapter).resolve():
                raise DriverError(f"{job.client}: trained on "
                                  f"{(d3 or {}).get('cluster_adapter')!r}, expected "
                                  f"{job.start_adapter} (cluster {job.cluster})")
            if float(d3["alpha"]) != CLUSTER_ALPHA:
                raise DriverError(f"{job.client}: cluster alpha {d3['alpha']} != {CLUSTER_ALPHA}")
        opt = man.get("optimization", {})
        if int(opt.get("chunk_budget", -1)) != job.settings["max_steps"]:
            raise DriverError(f"{job.client}: block budget {opt.get('chunk_budget')} != "
                              f"configured {job.settings['max_steps']}")
        cfg = read_json(ad / "adapter_config.json")
        validate_compatibility([cfg], [job.client], contract=CONTRACT_HYPERPARAMS)

    def aggregate_step(self, t: int, members: Dict[str, str]) -> None:
        d = self.rdir(t) / "aggregate"
        if self.done(d):
            self.log("  aggregate: done (checkpoint)")
            return
        self._fresh(d, "aggregate")
        # clusters are written next to the marker dir; clear any partial ones
        cl_root = self.rdir(t) / "clusters"
        if cl_root.exists():
            shutil.rmtree(cl_root)
        self.events.append(f"aggregate:{t}")
        out = {"round": t, "rule": RULE_ID, "membership": dict(members), "clusters": {}}
        t0 = time.time()
        for c in self.cluster_ids:
            contributors = sorted(k for k in self.clients if members[k] == c)
            start = self.cluster_adapter_after(t - 1, c)
            if not contributors:
                out["clusters"][c] = {
                    "contributors": [], "kept_previous": True,
                    "adapter": None if start is None else str(start.relative_to(self.out)),
                    "sha256": adapter_sha(start)}
                self.log(f"  aggregate {c}: no members this round, C_{t - 1} kept")
                continue
            residuals, weights = [], []
            for k in contributors:
                mk = self.done(self.train_dir(t, k))
                if mk is None:
                    raise DriverError(f"round {t}: {k} has no completed training")
                if mk["cluster"] != c:
                    raise DriverError(f"isolation: {k} trained in {mk['cluster']} but is "
                                      f"aggregated into {c}")
                if mk["start_sha256"] != adapter_sha(start):
                    raise DriverError(f"isolation: {k} trained on a different start adapter "
                                      f"than C_{t - 1}[{c}]")
                residuals.append(self.out / mk["adapter"])
                weights.append(mk["training_tokens"])
            ts = time.time()
            stats = fold_round(start, residuals, weights, self.rank, self.cluster_dir(t, c))
            out["clusters"][c] = {
                "contributors": contributors, "kept_previous": False,
                "adapter": str(self.cluster_dir(t, c).relative_to(self.out)),
                "aggregate_seconds": round(time.time() - ts, 2), **stats}
            self.log(f"  aggregate {c}: {contributors} weights "
                     f"{[round(w, 3) for w in stats['weights_normalized']]} "
                     f"SVD rel. err mean {stats['reconstruction_error_mean']:.4f}")
        out["aggregate_seconds"] = round(time.time() - t0, 2)
        write_json(d / "DONE.json", out)

    def recluster_step(self, t: int, members: Dict[str, str]) -> None:
        d = self.rdir(t) / "recluster"
        if self.done(d):
            self.log("  recluster: done (checkpoint)")
            return
        self._fresh(d, "recluster")
        self.events.append(f"recluster:{t}")
        assigner = make_assigner(self.cfg)
        assigner.assignment = dict(members)        # resume-safe: M_t from the checkpoint
        due = assigner.due(t)
        t0 = time.time()
        record = None
        if due:
            updates = {k: residual_as_cluster_adapter(self.train_dir(t, k) / "adapter")
                       for k in self.clients}
            record = assigner.maybe_recluster(t, updates, None)
        after = dict(assigner.assignment)
        rec = record.to_dict() if record else None
        write_json(d / "DONE.json", {
            "round": t, "mode": self.cfg["clustering"]["mode"], "due": due,
            "schedule": assigner.schedule(self.rounds),
            "assignment_before": dict(members), "assignment_after": after,
            "moved": {k: [members[k], after[k]] for k in self.clients if members[k] != after[k]},
            "decision": (rec["status"] if rec else
                         ("not_due" if self.cfg["clustering"]["mode"] == "dynamic"
                          else "static_mode")),
            "reason": (rec["reason"] if rec else
                       ("static arm: membership never re-evaluated"
                        if self.cfg["clustering"]["mode"] == "static"
                        else f"round {t} not in schedule {assigner.schedule(self.rounds)}")),
            "record": rec, "update_definition": "d_k = delta_W(C_{t-1}+d_k) - delta_W(C_{t-1})",
            "cluster_seconds": round(time.time() - t0, 2)})
        self.log(f"  recluster: due={due} decision="
                 f"{read_json(d / 'DONE.json')['decision']} moved="
                 f"{read_json(d / 'DONE.json')['moved']}")

    def deliver_step(self, t: int) -> Dict[str, Optional[Path]]:
        d = self.rdir(t) / "deliver"
        after = read_json(self.rdir(t) / "recluster" / "DONE.json")["assignment_after"]
        served = {k: self.cluster_adapter_after(t, after[k]) for k in self.clients}
        mk = self.done(d)
        if mk:
            for k in self.clients:     # the checkpoint must still describe these files
                if mk["delivered"][k]["sha256"] != adapter_sha(served[k]):
                    raise DriverError(f"round {t}: delivered adapter for {k} changed on disk")
            return served
        self._fresh(d, "deliver")
        write_json(d / "DONE.json", {"round": t, "delivered": {
            k: {"cluster": after[k],
                "adapter": None if served[k] is None else str(served[k].relative_to(self.out)),
                "sha256": adapter_sha(served[k])} for k in self.clients}})
        return served

    def eval_step(self, t: int, served: Dict[str, Optional[Path]]) -> None:
        d = self.rdir(t) / "eval"
        if self.done(d):
            self.log("  eval: done (checkpoint)")
            return
        self._fresh(d, "eval")
        self.events.append(f"eval:{t}")
        t0 = time.time()
        job = EvalJob(round_id=t, served=dict(served), out_dir=d,
                      settings=dict(self.cfg.get("eval_settings", {})))
        self.backend.evaluate(job)
        missing = [k for k in self.clients if not (d / f"{short(k)}.json").exists()]
        if missing:
            raise DriverError(f"round {t}: evaluation wrote no result for {missing}")
        for k in self.clients:
            r = read_json(d / f"{short(k)}.json")
            want = adapter_sha(served[k])
            if r.get("adapter_sha256") != want:
                raise DriverError(f"round {t}: {k} was evaluated on adapter "
                                  f"{r.get('adapter_sha256')}, served {want}")
        write_json(d / "DONE.json", {"round": t, "eval_seconds": round(time.time() - t0, 1),
                                     "clients": self.clients})

    # ---- whole run --------------------------------------------------------
    def run(self) -> dict:
        self._claim_out_dir()
        self.log(f"[{self.arm}] round 0: evaluate the base model for every client")
        self.eval_step(0, {k: None for k in self.clients})
        for t in range(1, self.rounds + 1):
            if self.done(self.rdir(t) / "eval") and self.done(self.rdir(t) / "deliver"):
                self.log(f"[{self.arm}] round {t}: complete (checkpoint)")
                continue
            members = self.membership_at_start(t)
            self.log(f"[{self.arm}] round {t}: membership {members}")
            self.train_step(t, members)
            self.aggregate_step(t, members)
            self.recluster_step(t, members)
            served = self.deliver_step(t)
            self.eval_step(t, served)
        problems = self.isolation_violations()
        summary = {"arm": self.arm, "rounds": self.rounds, "complete": True,
                   "isolation_violations": problems,
                   "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        write_json(self.out / "run_complete.json", summary)
        if problems:
            raise DriverError("isolation violations: " + "; ".join(problems))
        return summary

    def isolation_violations(self) -> List[str]:
        """Re-derive the isolation rule from the saved checkpoints."""
        problems: List[str] = []
        for t in range(1, self.rounds + 1):
            members = self.membership_at_start(t)
            agg = read_json(self.rdir(t) / "aggregate" / "DONE.json")
            for c, info in agg["clusters"].items():
                stray = [k for k in info["contributors"] if members[k] != c]
                if stray:
                    problems.append(f"round {t}: {c} aggregated non-members {stray}")
            for k in self.clients:
                mk = read_json(self.train_dir(t, k) / "DONE.json")
                start = self.cluster_adapter_after(t - 1, members[k])
                if mk["cluster"] != members[k] or mk["start_sha256"] != adapter_sha(start):
                    problems.append(f"round {t}: {k} did not train on C_{t - 1}[{members[k]}]")
            after = read_json(self.rdir(t) / "recluster" / "DONE.json")["assignment_after"]
            dl = read_json(self.rdir(t) / "deliver" / "DONE.json")["delivered"]
            for k in self.clients:
                if dl[k]["cluster"] != after[k]:
                    problems.append(f"round {t}: {k} was sent {dl[k]['cluster']}'s adapter "
                                    f"but is assigned to {after[k]}")
        return problems
