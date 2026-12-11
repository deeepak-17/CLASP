"""Held-out evaluation worker for the real static-vs-dynamic run (one round).

Called by ``run_real.py`` in its own process with a job JSON:

    {"round": t, "corpus_root": "...", "served": {client: adapter_dir | null},
     "out_dir": "...", "settings": {...}}

Loads the NF4 base model once, then for every client measures, on that
client's ``held_out/`` split only (never trained on):

* held-out loss / perplexity over every held-out block (``edge.train_client.evaluate``);
* next-line completion exact match and edit similarity on the deterministic
  held-out problems (``edge.completion_eval`` + P5's ``evaluation.completion``),
  greedy decoding, with every prediction and reference saved.

``null`` means the base model with no adapter (round 0). Writes
``<out_dir>/<client-name>.json`` per client.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(job_path: str) -> None:
    import torch
    from peft import PeftModel

    from edge.chunking import pack_client
    from edge.completion_eval import client_examples, evaluate_completion
    from edge.model_loader import load_model
    from edge.train_client import evaluate, set_determinism

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    s = job["settings"]
    out_dir = Path(job["out_dir"])
    corpus = Path(job["corpus_root"])
    set_determinism(int(s.get("seed", 0)))

    t_load = time.time()
    model, tokenizer, profile = load_model("dev")
    model.config.use_cache = True
    load_seconds = round(time.time() - t_load, 1)
    if profile.model_id != s["base_model"]:
        raise SystemExit(f"profile model {profile.model_id} != configured {s['base_model']}")

    served = {c: (Path(p) if p else None) for c, p in job["served"].items()}
    # base-model clients first, while the model has no adapter at all
    order = sorted(served, key=lambda c: (served[c] is not None, c))
    names: dict = {}
    peft_model = None

    for client in order:
        adapter = served[client]
        cdir = corpus / client
        t0 = time.time()
        if adapter is not None:
            key = str(adapter.resolve())
            if key not in names:
                name = f"a{len(names)}"
                if peft_model is None:
                    peft_model = PeftModel.from_pretrained(model, key, adapter_name=name)
                else:
                    peft_model.load_adapter(key, adapter_name=name)
                names[key] = name
            peft_model.set_adapter(names[key])
            active = peft_model
        else:
            if peft_model is not None:
                raise SystemExit("internal: base-model client after an adapter was loaded")
            active = model
        active.eval()
        _train, held = pack_client(cdir, tokenizer, seq_len=int(s["seq_len"]))
        t_ppl = time.time()
        ppl = evaluate(active, held["chunks"], tokenizer.pad_token_id)
        ppl_seconds = round(time.time() - t_ppl, 1)
        examples = client_examples(cdir, int(s["max_examples"]), int(s["stride"]))
        if not examples:
            raise SystemExit(f"{client}: no held-out completion examples")
        comp = evaluate_completion(active, tokenizer, examples, ppl["perplexity"],
                                   prompt_tokens=int(s["prompt_tokens"]),
                                   max_new_tokens=int(s["max_new_tokens"]),
                                   batch_size=int(s["batch_size"]))
        result = {
            "client": client, "round": job["round"],
            "split": "held_out (never trained on)",
            "adapter": str(adapter) if adapter else None,
            "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors") if adapter else None,
            "served_model": ("base + 1.0 * cluster adapter" if adapter else "base model, no adapter"),
            "held_out_loss": ppl["loss"], "held_out_perplexity": ppl["perplexity"],
            "held_out_tokens": ppl["n_tokens"], "held_out_files": held["n_files"],
            "held_out_blocks": held["n_chunks"], "held_out_order_sha256": held["order_sha256"],
            "exact_match": comp["in_project"]["exact_match"],
            "edit_similarity": comp["in_project"]["edit_similarity"],
            "n_examples": len(examples), "examples_sha256": comp["examples_sha256"],
            "decoding": comp["decoding"], "predictions": comp["rows"],
            "timings": {"perplexity_seconds": ppl_seconds,
                        "completion_seconds": comp["wall_seconds"],
                        "client_total_seconds": round(time.time() - t0, 1),
                        "model_load_seconds": load_seconds},
            "settings": s,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
        out = out_dir / f"{client.split('/')[-1]}.json"
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        tmp.replace(out)
        print(f"  eval {client:34s} ppl {ppl['perplexity']:.4f}  EM "
              f"{result['exact_match']:.4f}  ES {result['edit_similarity']:.4f}  "
              f"({result['timings']['client_total_seconds']}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
