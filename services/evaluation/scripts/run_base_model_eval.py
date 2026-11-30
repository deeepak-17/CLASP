#!/usr/bin/env python3
"""Phase III baseline A: frozen base model, next-line completion on a fixed held-out sample.

Builds each federated client's canonical held-out example set (identical to the
edge lane's), checks it against the recorded held-out manifest, draws a fixed
stratified sample (default 50), generates one greedy completion per example,
scores edit similarity + exact match, and writes per-example rows, aggregates,
schema-validated ``EvalResult`` documents and a full reproducibility record.

Backends
--------
``transformers``  the real model (HF Transformers), unquantized, on ``--device``.
``mock``          MockEdgeInferenceClient — tests the pipeline only; every
                  artefact is labelled DEMO_TEST and must never be quoted as a
                  model result.

Usage::

    python scripts/run_base_model_eval.py --backend transformers --device mps --n 50
    python scripts/run_base_model_eval.py --backend transformers --device mps --n 3 --label smoke
    python scripts/run_base_model_eval.py --backend mock --n 50
"""

from __future__ import annotations

import json
import sys
import time

import _bootstrap  # noqa: F401

from _cli import EXIT_FAILURE, EXIT_OK, base_parser, run_cli, setup_logging
from evaluation.eval_harness.base_model_eval import (
    client_examples,
    environment_info,
    sample_fingerprint,
    score_sample,
    select_stratified_sample,
)
from evaluation.eval_harness.heldout_manifest import FEDERATION
from evaluation.eval_harness.in_project import InProjectConfig
from evaluation import completion as _canonical
from evaluation.interfaces.contracts import (
    AdapterKind,
    AdapterRef,
    BenchmarkName,
    EvalResult,
    InProjectMetrics,
)
from evaluation.interfaces.edge_client import MockEdgeInferenceClient
from evaluation.interfaces.validation import validate_document
from evaluation.utils.io_utils import write_json
from evaluation.utils.paths import project_paths
from evaluation.utils.reporting import MarkdownReport
from evaluation.utils.timing import file_timestamp, utc_timestamp

HELDOUT_MANIFEST = "results/heldout_split/heldout_manifest_v1.json"
PERPLEXITY_NOTE = (
    "null: the EdgeInferenceClient interface returns text, not logits, and the repo keeps one "
    "perplexity implementation (edge.train_client.evaluate, held-out blocks). Base held-out "
    "perplexity per client is recorded in results/edge_rounds/round1_manifest.json.")


def _build_client(args):
    if args.backend == "mock":
        return MockEdgeInferenceClient(model_id=f"mock/{args.model_id}")
    from evaluation.interfaces.edge_transformers_adapter import TransformersEdgeInferenceClient

    return TransformersEdgeInferenceClient(
        args.model_id, load_in_4bit=args.nf4, device_map=args.device, dtype=args.dtype,
        revision=args.revision, prompt_tokens=args.prompt_tokens)


def _report(doc: dict, path) -> None:
    real = doc["provenance"] == "REAL"
    r = MarkdownReport(title=f"CLASP-P5 · Base-model evaluation ({doc['label']})",
                       subtitle="Phase III baseline A — frozen DeepSeek-Coder, no adapter")
    r.heading("1. Verdict", level=2)
    r.paragraph(
        f"**{doc['provenance']}** — {doc['overall']['n_examples']} held-out examples, "
        f"{doc['overall']['generation_errors']} generation error(s), "
        f"{len(doc['contract_failures'])} contract failure(s). "
        + ("Real model output." if real else
           "MOCK backend: the numbers test the pipeline only and are NOT a model result."))
    r.heading("2. Aggregate", level=2)
    o = doc["overall"]
    r.table(["Scope", "Examples", "Edit similarity", "Exact match", "Errors"],
            [["all clients", o["n_examples"], o["edit_similarity"], o["exact_match"], o["generation_errors"]]]
            + [[k, v["n_examples"], v["edit_similarity"], v["exact_match"], v["generation_errors"]]
               for k, v in doc["per_client"].items()])
    counts = [v["n_examples"] for v in doc["per_client"].values()]
    r.paragraph(f"Per-client figures rest on {min(counts)}–{max(counts)} examples each and are "
                "descriptive only; the full-size run (≤ 60 per client) is the Phase III measurement.")
    rep = doc["reproducibility"]
    r.heading("3. Reproducibility", level=2)
    r.bullets([
        f"Model: `{rep['model']['model_id']}` revision `{rep['model']['revision']}`, "
        f"{rep['model']['precision']}, device `{rep['model']['device']}`",
        f"Held-out manifest SHA-256: `{rep['heldout_manifest_sha256']}`",
        f"Sample: n={rep['sample']['n']}, seed {rep['sample']['seed']}, "
        f"fingerprint `{rep['sample']['sample_sha256']}`",
        f"Generation: greedy, max {rep['generation']['max_new_tokens']} new tokens, prompt "
        f"left-truncated to {rep['generation']['prompt_tokens']} tokens, cut at first newline",
        f"Evaluation: stride {rep['evaluation']['stride']}, ≤ {rep['evaluation']['max_examples_per_client']} "
        f"canonical examples per client, stripped comparison",
        f"Perplexity: {rep['perplexity_note']}",
        f"Wall time: {doc['timing']['generation_seconds']} s generation, "
        f"{doc['timing']['model_load_seconds']} s model load",
        f"Environment: Python {doc['environment']['python']}, torch "
        f"{doc['environment']['packages'].get('torch')}, transformers "
        f"{doc['environment']['packages'].get('transformers')}, "
        f"{doc['environment']['accelerator'].get('device_name')}",
    ])
    r.heading("4. Comparability caveats", level=2)
    r.bullets(doc["caveats"])
    r.heading("5. Examples (first 10)", level=2)
    r.table(["Client", "Line", "Target", "Prediction", "ES", "EM"],
            [[x["client"].split("/")[-1], x["line_number"], x["target"][:60], x["prediction"][:60],
              x["edit_similarity"], x["exact_match"]] for x in doc["rows"][:10]])
    r.paragraph(f"Full per-example rows: `{doc['results_path']}`. "
                "Generated by `scripts/run_base_model_eval.py`.")
    r.write(path)


def main(args) -> int:
    setup_logging(args)
    root = project_paths().root
    config = InProjectConfig(max_new_tokens=args.max_new_tokens)

    # 1. Canonical per-client example pools; check them against the recorded split manifest.
    heldout = json.loads((root / HELDOUT_MANIFEST).read_text(encoding="utf-8"))
    recorded = {c["key"]: c["examples"]["examples_sha256"] for c in heldout["clients"]}
    pools = {}
    for key, client_id, manifest_path, _ in FEDERATION:
        pools[key] = client_examples(key, client_id, manifest_path, root=root, config=config)
        got = _canonical.examples_fingerprint(pools[key])
        if got != recorded.get(key):
            print(f"{key}: example set {got[:12]} does not match the held-out manifest "
                  f"{str(recorded.get(key))[:12]} — rebuild it first", file=sys.stderr)
            return EXIT_FAILURE

    # 2. Fixed stratified sample.
    sample = select_stratified_sample(pools, args.n, seed=args.sample_seed)

    # 3. Model, generation, scoring.
    t0 = time.time()
    client = _build_client(args)
    load_s = round(time.time() - t0, 1)
    t1 = time.time()
    scored = score_sample(client, sample, config)
    gen_s = round(time.time() - t1, 1)

    real = args.backend != "mock"
    created_at = utc_timestamp()
    run_id = f"p5-base-{args.label}-{file_timestamp()}"

    # 4. Contract documents, one per client (version 0 = no adapter, as in run_in_project_eval.py).
    contract_docs, failures = [], []
    for key, agg in scored["per_client"].items():
        client_id = key.split("/")[-1]
        doc = EvalResult(
            adapter=AdapterRef(name=client_id, version=0, kind=AdapterKind.CLIENT),
            benchmark=BenchmarkName.HUMANEVAL,  # guard slot; guard not scored in this run
            pass_at_k={}, num_tasks=agg["n_examples"], num_samples_per_task=1,
            created_at=created_at, run_id=run_id,
            in_project=InProjectMetrics(edit_similarity=agg["edit_similarity"],
                                        exact_match=agg["exact_match"],
                                        n_examples=agg["n_examples"], perplexity=None),
            baseline_noise_band=0.0,
        ).to_dict()
        report = validate_document("eval_result", doc, document_name=f"{key} EvalResult")
        if not report.ok:
            failures.append(f"{key}: " + "; ".join(report.errors))
        contract_docs.append(doc)

    out_path = root / "results" / "base_model_eval" / f"{run_id}.json"
    doc = {
        "run_id": run_id,
        "label": args.label,
        "kind": "base_model_eval",
        "arm": "A_base_model",
        "created_at": created_at,
        "provenance": "REAL" if real else "DEMO_TEST",
        "backend": args.backend,
        "reproducibility": {
            "model": {
                "model_id": args.model_id if real else f"mock/{args.model_id}",
                "revision": args.revision if real else None,
                "adapters": [],
                "precision": (("NF4 4-bit base (bitsandbytes, as edge.model_loader), bf16 compute"
                               if args.nf4 else f"{args.dtype}, unquantized") if real else "n/a"),
                "device": getattr(client, "device", "n/a"),
            },
            "heldout_manifest": HELDOUT_MANIFEST,
            "heldout_manifest_sha256": heldout["manifest_sha256"],
            "dataset": {"corpora": heldout["datasets"]},
            "split": heldout["split_config"],
            "sample": {"n": args.n, "seed": args.sample_seed,
                       "method": "even per-client quota; members by sha256(seed:client:example_id)",
                       "sample_sha256": sample_fingerprint(sample),
                       "per_client_quota": {k: v["n_examples"] for k, v in scored["per_client"].items()}},
            "generation": {"strategy": "greedy", "do_sample": False, "num_beams": 1,
                           "max_new_tokens": config.max_new_tokens,
                           "prompt_tokens": args.prompt_tokens,
                           "truncated_at": "first newline", "seed": 0},
            "evaluation": {"max_examples_per_client": config.max_examples_per_client,
                           "stride": config.stride, "comparison": "line.strip()",
                           "metrics": ["edit_similarity", "exact_match"]},
            "perplexity_note": PERPLEXITY_NOTE,
        },
        "environment": environment_info(),
        "timing": {"model_load_seconds": load_s, "generation_seconds": gen_s,
                   "seconds_per_example": round(gen_s / max(len(sample), 1), 2)},
        "overall": scored["overall"],
        "per_client": scored["per_client"],
        "contract_failures": failures,
        "eval_results": contract_docs,
        "caveats": [
            ("NF4 4-bit base with P1's edge.model_loader quantization settings (CUDA): same "
             "precision as the edge lane." if args.nf4 else
             "Unquantized (float16/bfloat16) inference. P1's edge lane loads the base in NF4 4-bit "
             "(bitsandbytes, CUDA only), so these numbers are close to but not interchangeable with "
             "edge-lane numbers. Paper numbers must all come from one platform and precision."),
            "Single-prompt generation (no batching/left padding). Greedy decoding is "
            "deterministic for a fixed platform; it can differ across GPU kernels.",
            f"{len(sample)} examples is a pilot, not the Phase III measurement. Per-client values rest on "
            f"{min(q['n_examples'] for q in scored['per_client'].values())}–"
            f"{max(q['n_examples'] for q in scored['per_client'].values())} examples; "
            "client-requests' whole canonical pool is 5 examples.",
            "Perplexity not measured in this run (see perplexity_note).",
        ],
        "results_path": str(out_path.relative_to(root)),
        "rows": scored["rows"],
    }
    write_json(out_path, doc)
    if not args.no_report:
        _report(doc, root / "reports" / f"p5_base_model_{args.label}_report.md")

    o = scored["overall"]
    print(f"{doc['provenance']}  {run_id}")
    print(f"  examples={o['n_examples']} edit_similarity={o['edit_similarity']} "
          f"exact_match={o['exact_match']} errors={o['generation_errors']}")
    print(f"  sample_sha256={doc['reproducibility']['sample']['sample_sha256']}")
    print(f"  load {load_s}s, generation {gen_s}s; results {doc['results_path']}")
    for f in failures:
        print(f"  CONTRACT FAILURE: {f}")
    return EXIT_OK if not failures and o["generation_errors"] == 0 else EXIT_FAILURE


if __name__ == "__main__":
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=["transformers", "mock"], default="transformers")
    parser.add_argument("--model-id", default="deepseek-ai/deepseek-coder-1.3b-base")
    parser.add_argument("--revision", default="c919139c3a9b4070729c8b2cca4847ab29ca8d94",
                        help="pinned HF commit of the model weights")
    parser.add_argument("--device", default="auto", help="device_map: auto | mps | cpu | cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--nf4", action="store_true",
                        help="load the base in NF4 4-bit like P1's edge lane (CUDA + bitsandbytes)")
    parser.add_argument("--n", type=int, default=50, help="examples in the fixed sample")
    parser.add_argument("--sample-seed", type=int, default=20260616)
    parser.add_argument("--prompt-tokens", type=int, default=512, help="edge lane's left-truncation")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--label", default="50sample", help="run label used in file names")
    sys.exit(run_cli(main, parser.parse_args()))
