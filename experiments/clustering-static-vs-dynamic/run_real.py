"""Run ONE arm of the real static-vs-dynamic clustering experiment (P2, Dec 10).

    .venv\\Scripts\\python.exe experiments\\clustering-static-vs-dynamic\\run_real.py --arm static
    .venv\\Scripts\\python.exe experiments\\clustering-static-vs-dynamic\\run_real.py --arm dynamic

Repeat seeds (Dec 14): add ``--seed 1`` (or 2). The configs are derived from
the seed-0 files by ``real_driver.config_for_seed`` (only the training,
k-means and top-level seeds change) and written to ``results/real_seed1/<arm>``;
seed 0 keeps its configs, its run identity and ``results/real/<arm>``.

Each arm runs in its own process and its own output directory
(``results/real/<arm>/``), so the arms share no mutable state; both read the
same configs (checked to differ only in ``clustering.mode``) and start from
the same initial condition (C_0 = 0, the same seeds, the same data).

Re-running the same command resumes: every finished step is skipped (see
``real_driver.py``). ``--smoke`` runs the identical pipeline with 2 training
steps, 2 rounds and 4 completion problems into ``results/smoke/<arm>/``, to
prove the plumbing on the GPU; its numbers are NOT results and are labelled so.

The GPU work is done in child processes, one per training job and one per
round's evaluation:

* training: ``python -m edge.train_client`` (P1's trainer, unchanged
  settings: NF4 base, LoRA r16/a16 on q/k/v/o, lr, FedProx mu, seq len, block
  budget from the config), with ``--cluster-adapter C_{t-1} --alpha 1.0`` from
  round 2 on;
* evaluation: ``real_eval_worker.py``.

A child that exits non-zero stops the run with its log path; nothing is
skipped and no client is dropped.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from real_driver import (  # noqa: E402
    REPO, Driver, DriverError, EvalJob, TrainJob, check_arms_matched, check_seed_matched,
    config_for_seed, load_arm, short, check_package_origins, pin_repo_packages,
)

CHILD_ENV = pin_repo_packages()      # this repo's edge/cluster/contracts/evaluation first
CORPUS = REPO / "datasets" / "materialized"
PY = sys.executable


class SubprocessGPUBackend:
    name = "gpu-subprocess-v1"

    def __init__(self, corpus_root: Path, log) -> None:
        self.corpus_root = Path(corpus_root)
        self.log = log

    def _run(self, cmd, log_path: Path, what: str) -> float:
        env = dict(CHILD_ENV, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write("$ " + " ".join(str(c) for c in cmd) + "\n")
            fh.flush()
            proc = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT,
                                  cwd=str(REPO), env=env)
        if proc.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise DriverError(f"{what} failed (exit {proc.returncode}); log {log_path}\n{tail}")
        return round(time.time() - t0, 1)

    def train(self, job: TrainJob) -> None:
        s = job.settings
        # edge.train_client writes to <out-dir>/<client-dir-name>/; point it one level up
        parent = job.out_dir.parent
        cmd = [PY, "-m", "edge.train_client", "--client", job.client,
               "--corpus-root", self.corpus_root, "--profile", "dev",
               "--seq-len", s["seq_len"], "--max-steps", s["max_steps"], "--lr", s["lr"],
               "--fedprox-mu", s["fedprox_mu"], "--seed", job.seed, "--skip-base-eval",
               "--log-every", 25, "--out-dir", parent]
        if job.start_adapter is not None:
            cmd += ["--cluster-adapter", Path(job.start_adapter).resolve(),
                    "--alpha", s["cluster_alpha"]]
        wall = self._run(cmd, job.out_dir / "train.log", f"training {job.client} round {job.round_id}")
        if (job.out_dir.name != short(job.client)):
            raise DriverError(f"train dir {job.out_dir} does not match {job.client}")
        self.log(f"    trained {job.client} in {wall}s")

    def evaluate(self, job: EvalJob) -> None:
        spec = {"round": job.round_id, "corpus_root": str(self.corpus_root),
                "served": {c: (str(Path(p).resolve()) if p else None)
                           for c, p in job.served.items()},
                "out_dir": str(job.out_dir), "settings": job.settings}
        jp = job.out_dir / "eval_job.json"
        jp.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        wall = self._run([PY, str(HERE / "real_eval_worker.py"), jp], job.out_dir / "eval.log",
                         f"evaluation round {job.round_id}")
        self.log(f"    evaluated round {job.round_id} in {wall}s")


def smoke_config(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["local_training"]["max_steps"] = 2
    cfg["eval_settings"]["max_examples"] = 4
    cfg["rounds"] = 2
    cfg["smoke"] = "SMOKE TEST: plumbing check only, not experimental results"
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", required=True, choices=["static", "dynamic"])
    ap.add_argument("--out", help="output directory (default results/real/<arm>)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0,
                    help="run seed (repeat) under real_driver's seed policy; 0 = the configs "
                         "on disk, unchanged. Seed s > 0 writes to results/real_seed<s>/<arm>")
    args = ap.parse_args()

    static0, dynamic0 = load_arm("static"), load_arm("dynamic")
    check_arms_matched(static0, dynamic0)
    static, dynamic = config_for_seed(static0, args.seed), config_for_seed(dynamic0, args.seed)
    check_arms_matched(static, dynamic)
    check_seed_matched(static0, static)
    check_seed_matched(dynamic0, dynamic)
    cfg = static if args.arm == "static" else dynamic
    if args.smoke:
        cfg = smoke_config(cfg)
    kind = "smoke" if args.smoke else "real"
    if args.seed:
        kind += f"_seed{args.seed}"
    out = Path(args.out) if args.out else HERE / "results" / kind / args.arm
    log_path = out / "driver.log"
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    try:
        origins = check_package_origins()
        child = subprocess.run([PY, "-c", "import json,real_driver as r;"
                                "print(json.dumps(r.check_package_origins()))"],
                               cwd=str(HERE), env=CHILD_ENV, capture_output=True, text=True)
        if child.returncode != 0:
            raise DriverError(f"child processes would import packages from elsewhere: "
                              f"{child.stderr[-1500:]}")
    except DriverError as exc:
        log(f"STOPPED: {exc}")
        return 1
    log(f"[{args.arm}] seed {args.seed}; packages from {origins}; training seeds "
        f"{[cfg['local_training']['seed'] + t - 1 for t in range(1, cfg['rounds'] + 1)]}")
    backend = SubprocessGPUBackend(CORPUS, log)
    driver = Driver(cfg=cfg, arm=args.arm, out=out, backend=backend, log=log)
    try:
        summary = driver.run()
    except DriverError as exc:
        log(f"STOPPED: {exc}")
        return 1
    log(f"[{args.arm}] COMPLETE: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
