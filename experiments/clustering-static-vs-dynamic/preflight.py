"""Dec 7 -- preflight for the REAL static-vs-dynamic clustering run (code model).

Checks, without training anything:
  1. the two arm configs differ only in clustering.mode;
  2. GPU, Python packages and the cached base model;
  3. every client's materialized training data and held-out split;
  4. the evaluation entry point;
  5. a multi-round driver that joins edge training, per-cluster aggregation and
     ClusterAssigner on the real model.

Writes results/preflight.json and prints READY or BLOCKED with the exact
missing resources. Exit code 0 = ready, 2 = blocked.

Run from the repository root:
    .venv\\Scripts\\python.exe experiments\\clustering-static-vs-dynamic\\preflight.py
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CORPUS = REPO / "datasets" / "materialized"
HF_MODEL = "models--deepseek-ai--deepseek-coder-1.3b-base"


def load_arm(name: str) -> dict:
    arm = yaml.safe_load((HERE / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((HERE / "configs" / arm.pop("include")).read_text(encoding="utf-8"))
    for key, val in arm.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **val}
        else:
            base[key] = val
    return base


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k), b.get(k), f"{path}.{k}" if path else k)
        return out
    return [] if a == b else [path]


def main() -> int:
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str, blocking: bool = True) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail, "blocking": blocking})

    static, dynamic = load_arm("static"), load_arm("dynamic")
    differ = diff(static, dynamic)
    check("arms matched", differ == ["clustering.mode"], f"fields that differ: {differ}")

    try:
        import torch

        gpu = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if gpu else "none"
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30 if gpu else 0.0
        check("CUDA GPU", gpu, f"{name}, {mem:.1f} GiB")
    except Exception as exc:  # noqa: BLE001
        check("CUDA GPU", False, f"torch import failed: {exc}")

    for mod in ("transformers", "peft", "bitsandbytes", "safetensors"):
        try:
            m = importlib.import_module(mod)
            check(f"package {mod}", True, getattr(m, "__version__", "?"))
        except Exception as exc:  # noqa: BLE001
            check(f"package {mod}", False, str(exc))

    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    model_dir = hf_home / HF_MODEL
    check("base model cached", model_dir.exists(), str(model_dir))

    for client in static["clients"]:
        cdir = CORPUS / client
        repo, held = cdir / "repo", cdir / "held_out"
        n_held = sum(1 for p in held.rglob("*.py")) if held.exists() else 0
        ok = repo.exists() and held.exists() and n_held > 0
        check(f"data {client}", ok,
              f"{cdir.relative_to(REPO)}: repo={'yes' if repo.exists() else 'MISSING'}, "
              f"held_out .py files={n_held if held.exists() else 'MISSING'}")

    eval_mod = REPO / "services" / "edge" / "src" / "edge" / "completion_eval.py"
    check("held-out completion evaluator", eval_mod.exists(), str(eval_mod.relative_to(REPO)))
    driver = HERE / "run_real.py"
    lib = HERE / "real_driver.py"
    check("multi-round real driver (edge training + per-cluster SVD + ClusterAssigner)",
          driver.exists() and lib.exists(),
          f"{driver.relative_to(REPO)} + {lib.relative_to(REPO)} "
          f"{'present' if driver.exists() and lib.exists() else 'MISSING'}; composition rule: "
          f"{static.get('composition', {}).get('rule', 'NOT CONFIGURED')}")
    check("composition rule configured", bool(static.get("composition", {}).get("rule")),
          str(static.get("composition")))
    audit = HERE / "results" / "data_audit.json"
    if audit.exists():
        a = json.loads(audit.read_text(encoding="utf-8"))
        check("data audit (fingerprints, split leakage)", a.get("status") == "PASS",
              f"{a.get('status')} at {a.get('utc')} (data_audit.py)")
    else:
        check("data audit (fingerprints, split leakage)", False, "run data_audit.py first")

    free_gb = shutil.disk_usage(REPO).free / 2**30
    check("disk space", free_gb > 10, f"{free_gb:.0f} GiB free", blocking=False)
    steps = static["local_training"]["max_steps"]
    est_h = 2 * static["rounds"] * len(static["clients"]) * steps * 2.38 / 3600
    check("GPU time estimate", True,
          f"~{est_h:.1f} h training for both arms (2.38 s/step measured Nov 20 on RTX 3050), "
          "plus held-out evaluation", blocking=False)

    blocked = [c for c in checks if c["blocking"] and not c["ok"]]
    report = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "BLOCKED" if blocked else "READY",
        "checks": checks,
        "missing": [f"{c['check']}: {c['detail']}" for c in blocked],
    }
    out = HERE / "results" / "preflight.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for c in checks:
        print(f"[{'ok' if c['ok'] else ('MISSING' if c['blocking'] else 'warn')}] {c['check']}: {c['detail']}")
    print(f"\n{report['status']}" + ("" if not blocked else f" -- {len(blocked)} missing resource(s)"))
    print(f"wrote {out}")
    return 2 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
