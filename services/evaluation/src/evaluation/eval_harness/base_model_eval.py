"""Base-model (and any-arm) evaluation on a fixed sample of held-out examples.

Phase III baseline A ("frozen base, no adapter") and the template the other
arms reuse. It adds nothing to the metric; everything is reused:

* example construction  -> :func:`eval_harness.in_project.build_completion_examples`
  (the canonical selection, identical to ``edge.completion_eval``)
* held-out split        -> :func:`partitions.materialize.split_held_out`
* generation + scoring  -> :class:`eval_harness.in_project.InProjectEvaluator`
  (edit similarity / exact match from :mod:`evaluation.completion`)
* contract              -> ``EvalResult`` / ``InProjectMetrics`` (schema-validated)

What is new here is only (1) a deterministic **stratified sub-sample** of the
canonical per-client example sets, so a small run (50 examples) still covers
all six clients and is a fixed, fingerprinted set; and (2) a **reproducibility
record** (model + revision, dataset/split hashes, generation and evaluation
config, environment) written next to the per-example rows.
"""

from __future__ import annotations

import hashlib
import platform
import sys
from dataclasses import dataclass
from importlib import metadata
from typing import Any, Mapping, Sequence

from evaluation import completion as _canonical
from evaluation.eval_harness.in_project import (
    CompletionExample,
    InProjectConfig,
    InProjectEvaluator,
    build_completion_examples,
)
from evaluation.interfaces.edge_client import EdgeInferenceClient
from evaluation.partitions.materialize import split_held_out
from evaluation.partitions.partitioner import load_partition_manifest, load_shard_records
from evaluation.utils.errors import EvaluationError

__all__ = [
    "SampledExample",
    "allocate",
    "client_examples",
    "environment_info",
    "score_sample",
    "select_stratified_sample",
    "sample_fingerprint",
]


@dataclass(frozen=True)
class SampledExample:
    """A canonical completion example tagged with the client it came from."""

    client_key: str
    example: CompletionExample


def client_examples(key: str, client_id: str, manifest_path, *, root, config: InProjectConfig
                    ) -> list[CompletionExample]:
    """The canonical held-out example set of one client (same as the edge lane's)."""
    manifest = load_partition_manifest(root / manifest_path)
    records = load_shard_records(manifest, client_id)
    _, held = split_held_out(records, client_id=client_id, seed=config.seed,
                             fraction=config.held_out_fraction)
    return build_completion_examples(held, config=config)


def allocate(total: int, available: Mapping[str, int]) -> dict[str, int]:
    """Split ``total`` across clients as evenly as their pools allow.

    Even shares first (remainder to clients in sorted-key order); a client
    that cannot fill its share gives the shortfall to the others. Deterministic.
    """
    if total < 1:
        raise EvaluationError("sample size must be >= 1")
    if total > sum(available.values()):
        raise EvaluationError(f"asked for {total} examples but only {sum(available.values())} exist")
    alloc = {k: 0 for k in available}
    remaining = total
    open_keys = sorted(k for k, v in available.items() if v > 0)
    while remaining and open_keys:
        share, extra = divmod(remaining, len(open_keys))
        for i, key in enumerate(open_keys):
            want = share + (1 if i < extra else 0)
            take = min(want, available[key] - alloc[key])
            alloc[key] += take
            remaining -= take
        open_keys = [k for k in open_keys if alloc[k] < available[k]]
    return alloc


def _rank(seed: int, client_key: str, example_id: str) -> str:
    return hashlib.sha256(f"{seed}:{client_key}:{example_id}".encode("utf-8")).hexdigest()


def select_stratified_sample(pools: Mapping[str, Sequence[CompletionExample]], total: int,
                             *, seed: int) -> list[SampledExample]:
    """Fixed stratified sample: per-client quota from :func:`allocate`, members by seeded hash.

    Within a client, examples are ranked by ``sha256(seed:client:example_id)``
    and the first ``quota`` taken, then restored to canonical (file, line) order.
    Same pools + seed + total -> the same sample, on any machine.
    """
    quotas = allocate(total, {k: len(v) for k, v in pools.items()})
    out: list[SampledExample] = []
    for key in sorted(pools):
        pool = list(pools[key])
        chosen = sorted(pool, key=lambda ex: _rank(seed, key, ex.example_id))[: quotas[key]]
        order = {ex.example_id: i for i, ex in enumerate(pool)}
        out.extend(SampledExample(key, ex) for ex in sorted(chosen, key=lambda ex: order[ex.example_id]))
    return out


def sample_fingerprint(sample: Sequence[SampledExample]) -> str:
    """SHA-256 over (client, file, line) of the sample: the sample's identity."""
    h = hashlib.sha256()
    for s in sample:
        h.update(f"{s.client_key}:{s.example.file}:{s.example.line_no}\n".encode("utf-8"))
    return h.hexdigest()


def score_sample(client: EdgeInferenceClient, sample: Sequence[SampledExample],
                 config: InProjectConfig) -> dict[str, Any]:
    """Generate + score every sampled example; aggregate overall and per client."""
    if not sample:
        raise EvaluationError("empty sample")
    evaluator = InProjectEvaluator(client, config)
    scores = evaluator.score_examples([s.example for s in sample])

    rows = []
    for s, sc in zip(sample, scores):
        rows.append({
            "client": s.client_key,
            "example_id": s.example.example_id,
            "file": s.example.file,
            "line_number": s.example.line_number,
            "target": sc.target.strip(),
            "prediction": sc.prediction.strip(),
            "edit_similarity": round(sc.edit_similarity, 6),
            "exact_match": sc.exact_match,
            "error": sc.error,
        })

    def aggregate(subset_rows, subset_sample):
        scored = _canonical.score([r["prediction"] for r in subset_rows],
                                  [s.example for s in subset_sample])
        return {"edit_similarity": round(scored["edit_similarity"], 6),
                "exact_match": round(scored["exact_match"], 6),
                "n_examples": int(scored["n_examples"]),
                "generation_errors": sum(1 for r in subset_rows if r["error"])}

    per_client = {}
    for key in sorted({s.client_key for s in sample}):
        idx = [i for i, s in enumerate(sample) if s.client_key == key]
        per_client[key] = aggregate([rows[i] for i in idx], [sample[i] for i in idx])
    return {"overall": aggregate(rows, sample), "per_client": per_client, "rows": rows}


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def environment_info() -> dict[str, Any]:
    """Host, accelerator and package versions. Imports torch only if installed."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "packages": {p: _version(p) for p in
                     ("torch", "transformers", "accelerate", "peft", "bitsandbytes",
                      "safetensors", "huggingface-hub", "clasp-evaluation", "clasp-contracts")},
        "accelerator": {"cuda": False, "mps": False, "device_name": None},
    }
    try:
        import torch

        acc = info["accelerator"]
        acc["cuda"] = bool(torch.cuda.is_available())
        acc["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if acc["cuda"]:
            props = torch.cuda.get_device_properties(0)
            acc["device_name"] = props.name
            acc["memory_gb"] = round(props.total_memory / 1024**3, 2)
            acc["cuda_version"] = torch.version.cuda
        elif acc["mps"]:
            acc["device_name"] = "Apple Metal (MPS)"
    except ImportError:
        pass
    return info
