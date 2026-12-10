#!/usr/bin/env python3
"""Phase III baseline B: local-only LoRA — each client trains alone, no federation.

For each client: load the frozen base, measure held-out perplexity, attach a
LoRA adapter with the edge lane's pinned config, train it on the client's own
``repo/`` split only (no aggregation, no cluster adapter, alpha = 0), measure
held-out perplexity again, save the adapter, then score next-line completion on
the client's full canonical held-out example set — the same examples, prompts
and decoding as baseline A (``run_base_model_eval.py``) and as CLASP.

Reused, not reimplemented (imported from P1's ``services/edge``, unchanged):
``edge.chunking.pack_client`` (blocks), ``edge.train_client.build_schedule``,
``train`` (loop, LR schedule, clipping, divergence guard), ``evaluate``
(held-out perplexity, the repo's single implementation), ``set_determinism``
and the pinned ``LORA_*`` constants. P5's in-project evaluator scores completion.

``--nf4`` (CUDA machines, e.g. P1's RTX 2050): loads the base exactly as P1's
``edge.model_loader`` (NF4, bf16 compute, double quant) and attaches LoRA with P1's
``edge.lora_init.attach_lora`` (prepare_model_for_kbit_training + get_peft_model),
so training matches the edge lane and there is no platform deviation.

Without ``--nf4`` (default, Apple MPS) there is a platform deviation, recorded in
every result: the edge lane loads the base in
NF4 through bitsandbytes (CUDA only) and calls ``prepare_model_for_kbit_training``
(which upcasts a non-quantized model to fp32 — 5.4 GB, too large for an 8 GB
Mac). Here the base is bf16 on MPS and the identical ``LoraConfig`` is applied
with ``peft.get_peft_model``; gradient checkpointing as in the edge lane. These
adapters are therefore NOT interchangeable with NF4-trained CLASP adapters.

Budget: per-round block budget from ``services/edge/budget_plan.json`` (sqrt
policy) x ``--rounds-matched`` (default 1 = one round's budget, the setting of
P1's round-1 "client only" adapters). The design note recommends matching
CLASP's total rounds; that is an open team decision, so it is a flag.

Usage::

    python scripts/run_local_only.py --seed 0                       # all six clients, Mac (MPS, bf16)
    python scripts/run_local_only.py --seed 0 --device cuda --nf4   # all six clients, CUDA, as P1
    python scripts/run_local_only.py --seed 0 --clients web/client-requests --max-steps 2 --max-examples 3   # smoke
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from evaluation.eval_harness.base_model_eval import environment_info
from evaluation.eval_harness.heldout_manifest import FEDERATION
from evaluation.eval_harness.in_project import InProjectConfig, InProjectEvaluator
from evaluation import completion as _canonical
from evaluation.eval_harness.base_model_eval import client_examples
from evaluation.utils.io_utils import write_json
from evaluation.utils.paths import project_paths
from evaluation.utils.timing import file_timestamp, utc_timestamp

ROOT = project_paths().root                      # services/evaluation
REPO = ROOT.parent.parent
sys.path.insert(0, str(REPO / "services" / "edge" / "src"))   # P1's package, imported unchanged

HELDOUT_MANIFEST = "results/heldout_split/heldout_manifest_v1.json"
BUDGET_PLAN = REPO / "services" / "edge" / "budget_plan.json"
ADAPTER_ROOT = REPO / "experiments" / "nonfed-baselines" / "results" / "local_only"   # gitignored


def _sha256_dir(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(f.relative_to(path).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _free():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _load_base(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    tok.pad_token = tok.eos_token          # as edge.model_loader
    if args.nf4:                           # identical to edge.model_loader.load_model
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id, revision=args.revision, quantization_config=bnb, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id, revision=args.revision, torch_dtype=getattr(torch, args.train_dtype)
        ).to(args.device)
    model.config.use_cache = False
    return model, tok


def attach_adapter(model, args):
    """The edge lane's pinned LoRA. NF4: P1's attach_lora itself; MPS: same LoraConfig, no fp32 upcast."""
    from peft import LoraConfig, get_peft_model
    from edge.train_client import LORA_ALPHA, LORA_DROPOUT, LORA_R, LORA_TARGET_MODULES

    r = getattr(args, "lora_r", None) or LORA_R      # --lora-r: rank sweep (RepairLLaMA RQ2a); alpha stays pinned
    if args.nf4:
        from edge.lora_init import attach_lora
        return attach_lora(model, r=r, lora_alpha=LORA_ALPHA,
                           target_modules=LORA_TARGET_MODULES, dropout=LORA_DROPOUT)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = LoraConfig(r=r, lora_alpha=LORA_ALPHA, target_modules=list(LORA_TARGET_MODULES),
                        lora_dropout=LORA_DROPOUT, task_type="CAUSAL_LM")
    return get_peft_model(model, config)


def peak_vram_gb():
    import torch

    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3) if torch.cuda.is_available() else None


def platform_note(args) -> str:
    if args.nf4:
        return ("none: NF4 base and LoRA attach exactly as P1's edge.model_loader / edge.lora_init "
                "(CUDA, bitsandbytes); same LoraConfig, data, schedule, loop and LR as the edge lane.")
    return ("bf16 base on Apple MPS with peft.get_peft_model; the edge lane trains on an "
            "NF4 base (bitsandbytes, CUDA). Same LoraConfig, data, schedule, loop and LR; "
            "adapters are not interchangeable with NF4-trained CLASP adapters.")


def train_one(key: str, client_dir: Path, args, run_dir: Path) -> dict:
    import torch
    from edge.chunking import pack_client, split_summary
    from edge.train_client import (LORA_ALPHA, LORA_DROPOUT, LORA_R, LORA_TARGET_MODULES,
                                   build_schedule, evaluate, set_determinism, train)

    set_determinism(args.seed)
    model, tok = _load_base(args)
    train_split, held_split = pack_client(client_dir, tok, seq_len=args.seq_len)

    plan = json.loads(BUDGET_PLAN.read_text(encoding="utf-8"))
    per_round = int(plan["clients"][key]["chunk_budget"])
    budget = args.max_steps or per_round * args.rounds_matched

    t0 = time.time()
    base_ppl = None if args.skip_ppl else evaluate(model, held_split["chunks"], tok.pad_token_id)

    model = attach_adapter(model, args)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    schedule = build_schedule(train_split["n_chunks"], budget, 1, 1, random.Random(args.seed))
    history = train(model, train_split["chunks"], schedule, tok.pad_token_id, lr=args.lr,
                    grad_accum=1, warmup_ratio=args.warmup_ratio, grad_clip=args.grad_clip,
                    log_every=args.log_every)
    adapted_ppl = None if args.skip_ppl else evaluate(model, held_split["chunks"], tok.pad_token_id)

    adapter_dir = run_dir / key.replace("/", "__") / "adapter"
    model.save_pretrained(adapter_dir)
    train_seconds = round(time.time() - t0, 1)
    del model
    _free()

    return {
        "budget": {"per_round_blocks": per_round, "rounds_matched": args.rounds_matched,
                   "blocks": budget, "policy": plan.get("policy")},
        "data": {"train": split_summary(train_split), "held_out": split_summary(held_split)},
        "lora": {"r": args.lora_r or LORA_R, "lora_alpha": LORA_ALPHA,
                 "target_modules": list(LORA_TARGET_MODULES), "lora_dropout": LORA_DROPOUT,
                 "trainable_params": trainable},
        "optimization": {"lr": args.lr, "scheduler": "cosine_with_warmup",
                         "warmup_ratio": args.warmup_ratio, "grad_clip": args.grad_clip,
                         "micro_batch": 1, "grad_accum": 1, "seq_len": args.seq_len},
        "training": {k: v for k, v in history.items() if k != "history"},
        "loss_curve": [h.get("loss") for h in history.get("history", [])],
        "perplexity": {"base": base_ppl, "local_only": adapted_ppl,
                       "delta": (round(adapted_ppl["perplexity"] - base_ppl["perplexity"], 4)
                                 if base_ppl and adapted_ppl else None)},
        "adapter_dir": str(adapter_dir.relative_to(REPO)),
        "adapter_sha256": _sha256_dir(adapter_dir),
        "train_seconds": train_seconds,
        "peak_vram_gb": peak_vram_gb(),
        "torch_mps_bf16": str(torch.backends.mps.is_available()),
    }


def load_pool(key: str, client_id: str, manifest_path: str, args, config) -> list:
    pool = client_examples(key, client_id, manifest_path, root=ROOT, config=config)
    return pool[: args.max_examples] if args.max_examples else pool


def make_eval_client(name: str, kind_name: str, adapter_dir: Path, args):
    """base + one adapter, loaded like baseline A (NF4 with --nf4, else --eval-dtype)."""
    from evaluation.interfaces.contracts import AdapterKind, AdapterRef
    from evaluation.interfaces.edge_transformers_adapter import (LoraComposition,
                                                                 TransformersEdgeInferenceClient)

    ref = AdapterRef(name=name, version=1, kind=getattr(AdapterKind, kind_name))
    return TransformersEdgeInferenceClient(
        args.model_id, adapters=[LoraComposition(ref=ref, local_path=str(adapter_dir))],
        load_in_4bit=args.nf4, device_map=("cuda" if args.nf4 else args.device), dtype=args.eval_dtype,
        revision=args.revision, prompt_tokens=args.prompt_tokens)


def score_pool(client, pool: list, config) -> dict:
    t0 = time.time()
    scores = InProjectEvaluator(client, config).score_examples(pool)
    scored = _canonical.score([s.prediction for s in scores], pool)
    return {
        "n_examples": int(scored["n_examples"]),
        "edit_similarity": round(scored["edit_similarity"], 6),
        "exact_match": round(scored["exact_match"], 6),
        "examples_sha256": _canonical.examples_fingerprint(pool),
        "generation_errors": sum(1 for s in scores if s.error),
        "eval_seconds": round(time.time() - t0, 1),
        "rows": [{"example_id": s.example_id, "line_number": s.line_number,
                  "target": s.target.strip(), "prediction": s.prediction.strip(),
                  "edit_similarity": round(s.edit_similarity, 6), "exact_match": s.exact_match,
                  "error": s.error} for s in scores],
    }


def eval_one(key: str, client_id: str, manifest_path: str, adapter_dir: Path, args, config) -> dict:
    pool = load_pool(key, client_id, manifest_path, args, config)
    client = make_eval_client(f"local-only-{client_id}-s{args.seed}", "CLIENT", adapter_dir, args)
    try:
        return score_pool(client, pool, config)
    finally:
        del client
        _free()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clients", nargs="*", help="federation keys; default all six")
    ap.add_argument("--model-id", default="deepseek-ai/deepseek-coder-1.3b-base")
    ap.add_argument("--revision", default="c919139c3a9b4070729c8b2cca4847ab29ca8d94")
    ap.add_argument("--device", default="mps", help="mps | cuda | cpu")
    ap.add_argument("--nf4", action="store_true", help="NF4 base exactly as P1's edge lane (CUDA only)")
    ap.add_argument("--train-dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--eval-dtype", default="float16", help="same as baseline A's eval")
    ap.add_argument("--lr", type=float, default=1.0e-3)          # experiments/w4w5-g2-g3-round
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--rounds-matched", type=int, default=1)
    ap.add_argument("--lora-r", type=int, help="LoRA rank override (rank sweep); default P1's pinned 16")
    ap.add_argument("--max-steps", type=int, help="override the block budget (smoke tests)")
    ap.add_argument("--max-examples", type=int, help="cap completion examples (smoke tests)")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--label", default="seed{seed}")
    args = ap.parse_args()

    label = args.label.format(seed=args.seed)
    run_id = f"p5-local-only-{label}-{file_timestamp()}"
    run_dir = ADAPTER_ROOT / run_id
    out_path = ROOT / "results" / "local_only" / f"{run_id}.json"
    heldout = json.loads((ROOT / HELDOUT_MANIFEST).read_text(encoding="utf-8"))
    config = InProjectConfig(max_new_tokens=args.max_new_tokens)
    chosen = [f for f in FEDERATION if not args.clients or f[0] in args.clients]
    materialized = REPO / "datasets" / "materialized"

    doc = {
        "run_id": run_id, "arm": "B_local_only", "created_at": utc_timestamp(),
        "provenance": "REAL" if not (args.max_steps or args.max_examples) else "REAL_SMOKE",
        "seed": args.seed,
        "model": {"model_id": args.model_id, "revision": args.revision,
                  "train_dtype": "nf4 (bf16 compute)" if args.nf4 else args.train_dtype,
                  "eval_dtype": "nf4 (bf16 compute)" if args.nf4 else args.eval_dtype,
                  "device": "cuda" if args.nf4 else args.device, "nf4": args.nf4},
        "heldout_manifest_sha256": heldout["manifest_sha256"],
        "platform_deviation": platform_note(args),
        "environment": environment_info(),
        "clients": {},
    }
    for key, client_id, manifest_path, mat in chosen:
        print(f"\n=== {key} (seed {args.seed}) ===", flush=True)
        entry: dict = {"client_id": client_id}
        try:
            entry["train"] = train_one(key, materialized / mat, args, run_dir)
            entry["in_project"] = eval_one(key, client_id, manifest_path,
                                           REPO / entry["train"]["adapter_dir"], args, config)
            ip = entry["in_project"]
            print(f"{key}: ES {ip['edit_similarity']} EM {ip['exact_match']} n={ip['n_examples']} "
                  f"ppl {entry['train']['perplexity']}", flush=True)
        except Exception as exc:  # one client failing must not lose the others
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"{key}: FAILED {entry['error']}", flush=True)
            _free()
        doc["clients"][key] = entry
        write_json(out_path, doc)          # checkpoint after every client
    doc["finished_at"] = utc_timestamp()
    write_json(out_path, doc)
    print(f"\nresults: {out_path.relative_to(ROOT)}")
    return 0 if all("error" not in c for c in doc["clients"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
