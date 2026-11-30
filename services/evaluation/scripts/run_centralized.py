#!/usr/bin/env python3
"""Phase III baseline C: centralized LoRA, the privacy-free upper bound.

One LoRA adapter is trained on the POOLED ``repo/`` training files of all six
clients (no federation, no privacy), then scored separately on every client's
canonical held-out examples, the same examples, prompts and decoding as
baselines A and B and as CLASP.

Mixing = matched exposure (design note §4.C, option 1, recommended): each
client contributes exactly its per-round block budget from
``services/edge/budget_plan.json`` x ``--rounds-matched``, the same blocks it
would see in CLASP and in baseline B. Those blocks are pooled and shuffled
together into one schedule (1,200 blocks per round-equivalent). So B and C see
the same data; only "one adapter per client" vs "one shared adapter" differs.

Training, model loading and evaluation are the exact code paths of
``run_local_only.py`` (P1's ``pack_client``, ``build_schedule``, ``train``,
``evaluate`` and pinned LoRA constants; ``--nf4`` = P1's NF4 loader and
``attach_lora``). Nothing is reimplemented.

Usage::

    python scripts/run_centralized.py --seed 0 --device cuda --nf4     # CUDA, as P1's edge lane
    python scripts/run_centralized.py --seed 0                         # Mac (MPS, bf16)
    python scripts/run_centralized.py --seed 0 --max-steps 4 --max-examples 3 --skip-ppl   # smoke
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time

import _bootstrap  # noqa: F401
import run_local_only as lo   # same folder; puts P1's services/edge/src on sys.path

from evaluation.eval_harness.base_model_eval import environment_info
from evaluation.eval_harness.heldout_manifest import FEDERATION
from evaluation.eval_harness.in_project import InProjectConfig
from evaluation.utils.io_utils import write_json
from evaluation.utils.timing import file_timestamp, utc_timestamp

ROOT, REPO = lo.ROOT, lo.REPO
ADAPTER_ROOT = REPO / "experiments" / "nonfed-baselines" / "results" / "centralized"   # gitignored


def pooled_schedule(splits: dict, plan: dict, args) -> tuple[list, list, dict]:
    """Matched-exposure pool: per-client budget blocks, then one shuffled schedule.

    Returns (pooled chunks, schedule of [index] micro-batches, per-client block counts).
    Deterministic for a seed: clients in FEDERATION order, one RNG.
    """
    from edge.train_client import build_schedule

    rng = random.Random(args.seed)
    chunks: list = []
    order: list[int] = []
    counts: dict = {}
    for key, (train_split, _held) in splits.items():
        budget = int(plan["clients"][key]["chunk_budget"]) * args.rounds_matched
        offset = len(chunks)
        chunks.extend(train_split["chunks"])
        picked = [offset + i for mb in build_schedule(train_split["n_chunks"], budget, 1, 1, rng) for i in mb]
        order.extend(picked)
        counts[key] = {"blocks": len(picked), "client_train_blocks": train_split["n_chunks"]}
    rng.shuffle(order)
    if args.max_steps:
        order = order[: args.max_steps]
    return chunks, [[i] for i in order], counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-id", default="deepseek-ai/deepseek-coder-1.3b-base")
    ap.add_argument("--revision", default="c919139c3a9b4070729c8b2cca4847ab29ca8d94")
    ap.add_argument("--device", default="mps", help="mps | cuda | cpu")
    ap.add_argument("--nf4", action="store_true", help="NF4 base exactly as P1's edge lane (CUDA only)")
    ap.add_argument("--train-dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--eval-dtype", default="float16")
    ap.add_argument("--lr", type=float, default=1.0e-3)          # same as run_local_only.py
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--rounds-matched", type=int, default=1)
    ap.add_argument("--max-steps", type=int, help="cap the pooled schedule (smoke tests)")
    ap.add_argument("--max-examples", type=int, help="cap completion examples per client (smoke tests)")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--label", default="seed{seed}")
    args = ap.parse_args()

    import torch
    from edge.chunking import pack_client, split_summary
    from edge.train_client import (LORA_ALPHA, LORA_DROPOUT, LORA_R, LORA_TARGET_MODULES,
                                   evaluate, set_determinism, train)

    label = args.label.format(seed=args.seed)
    run_id = f"p5-centralized-{label}-{file_timestamp()}"
    out_path = ROOT / "results" / "centralized" / f"{run_id}.json"
    adapter_dir = ADAPTER_ROOT / run_id / "adapter"
    heldout = json.loads((ROOT / lo.HELDOUT_MANIFEST).read_text(encoding="utf-8"))
    plan = json.loads(lo.BUDGET_PLAN.read_text(encoding="utf-8"))
    config = InProjectConfig(max_new_tokens=args.max_new_tokens)
    materialized = REPO / "datasets" / "materialized"

    doc = {
        "run_id": run_id, "arm": "C_centralized", "created_at": utc_timestamp(),
        "provenance": "REAL" if not (args.max_steps or args.max_examples) else "REAL_SMOKE",
        "seed": args.seed,
        "model": {"model_id": args.model_id, "revision": args.revision,
                  "train_dtype": "nf4 (bf16 compute)" if args.nf4 else args.train_dtype,
                  "eval_dtype": "nf4 (bf16 compute)" if args.nf4 else args.eval_dtype,
                  "device": "cuda" if args.nf4 else args.device, "nf4": args.nf4},
        "heldout_manifest_sha256": heldout["manifest_sha256"],
        "platform_deviation": lo.platform_note(args),
        "mixing": "matched_exposure",
        "adapter_kind_note": "contracts AdapterKind has no 'centralized' value; recorded as CLIENT kind",
        "environment": environment_info(),
    }

    set_determinism(args.seed)
    model, tok = lo._load_base(args)
    splits = {key: pack_client(materialized / mat, tok, seq_len=args.seq_len)
              for key, _cid, _mp, mat in FEDERATION}
    chunks, schedule, counts = pooled_schedule(splits, plan, args)
    print(f"pooled schedule: {len(schedule)} blocks from {len(counts)} clients", flush=True)

    t0 = time.time()
    base_ppl = {} if args.skip_ppl else {k: evaluate(model, h["chunks"], tok.pad_token_id)
                                         for k, (_t, h) in splits.items()}
    model = lo.attach_adapter(model, args)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    history = train(model, chunks, schedule, tok.pad_token_id, lr=args.lr, grad_accum=1,
                    warmup_ratio=args.warmup_ratio, grad_clip=args.grad_clip, log_every=args.log_every)
    peak = lo.peak_vram_gb()
    adapted_ppl = {} if args.skip_ppl else {k: evaluate(model, h["chunks"], tok.pad_token_id)
                                            for k, (_t, h) in splits.items()}
    model.save_pretrained(adapter_dir)
    train_seconds = round(time.time() - t0, 1)
    del model
    lo._free()

    doc["train"] = {
        "budget": {"policy": plan.get("policy"), "rounds_matched": args.rounds_matched,
                   "blocks": len(schedule), "per_client": counts},
        "lora": {"r": LORA_R, "lora_alpha": LORA_ALPHA, "target_modules": list(LORA_TARGET_MODULES),
                 "lora_dropout": LORA_DROPOUT},
        "optimization": {"lr": args.lr, "scheduler": "cosine_with_warmup",
                         "warmup_ratio": args.warmup_ratio, "grad_clip": args.grad_clip,
                         "micro_batch": 1, "grad_accum": 1, "seq_len": args.seq_len},
        "training": {k: v for k, v in history.items() if k != "history"},
        "loss_curve": [h.get("loss") for h in history.get("history", [])],
        "adapter_dir": str(adapter_dir.relative_to(REPO)),
        "adapter_sha256": lo._sha256_dir(adapter_dir),
        "train_seconds": train_seconds,
        "peak_vram_gb": peak,
    }
    doc["clients"] = {}
    write_json(out_path, doc)              # checkpoint: training done

    client = lo.make_eval_client(f"centralized-s{args.seed}", "CLIENT", adapter_dir, args)
    try:
        for key, client_id, manifest_path, _mat in FEDERATION:
            train_split, held_split = splits[key]
            entry: dict = {"client_id": client_id,
                           "data": {"train": split_summary(train_split), "held_out": split_summary(held_split)}}
            if base_ppl:
                b, a = base_ppl[key], adapted_ppl[key]
                entry["perplexity"] = {"base": b, "centralized": a,
                                       "delta": round(a["perplexity"] - b["perplexity"], 4)}
            try:
                pool = lo.load_pool(key, client_id, manifest_path, args, config)
                entry["in_project"] = lo.score_pool(client, pool, config)
                ip = entry["in_project"]
                print(f"{key}: ES {ip['edit_similarity']} EM {ip['exact_match']} n={ip['n_examples']}",
                      flush=True)
            except Exception as exc:  # one client failing must not lose the others
                entry["error"] = f"{type(exc).__name__}: {exc}"
                print(f"{key}: FAILED {entry['error']}", flush=True)
            doc["clients"][key] = entry
            write_json(out_path, doc)      # checkpoint after every client
    finally:
        del client
        lo._free()

    doc["finished_at"] = utc_timestamp()
    write_json(out_path, doc)
    print(f"\nresults: {out_path.relative_to(ROOT)}")
    return 0 if all("error" not in c for c in doc["clients"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
