"""Held-out split manifest and fingerprint — the fixed evaluation set for Phase III.

Why this exists
---------------
Every Phase III comparison (base vs local-only vs CLASP vs centralized, and
every other track's sweep points) is only valid if every arm is scored on the
SAME held-out files and the SAME completion examples. The split itself already
exists — :func:`partitions.materialize.split_held_out` at seed 20260616, 10% —
and this module does not change it. It *records* it:

* which files are held out per client (file_id, path, content SHA-256),
* that no held-out file — or held-out content — appears in the training side,
* that P5's split is identical to the one materialized for P1
  (``<repo>/datasets/materialized/<client>/materialize_manifest.json`` and the
  files on disk), so no arm is ever scored on a file it trained on,
* the canonical example-set fingerprint (``examples_sha256``) per client, from
  both the shard route and P1's directory route,

and reduces it all to one deterministic SHA-256 (``manifest_sha256``) that every
run manifest quotes. Identical inputs give an identical hash: the hash covers
canonical JSON (sorted keys, no whitespace) and excludes timestamps and
absolute paths.

Pure Python (no torch), read-only against partitions and materialized dirs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from evaluation import completion as _canonical
from evaluation.eval_harness.in_project import InProjectConfig, build_completion_examples
from evaluation.partitions.materialize import split_held_out
from evaluation.partitions.partitioner import load_partition_manifest, load_shard_records
from evaluation.utils.errors import EvaluationError
from evaluation.utils.io_utils import sha256_text

__all__ = [
    "HELDOUT_MANIFEST_VERSION",
    "ClientSpec",
    "FEDERATION",
    "build_heldout_manifest",
    "federation_specs",
    "canonical_sha256",
    "verify_heldout_manifest",
]

#: Bump when the manifest's hashed structure changes.
HELDOUT_MANIFEST_VERSION = "1.0.0"

#: File names that are operating-system metadata, not dataset content.
_OS_METADATA = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})


def canonical_sha256(payload: Any) -> str:
    """SHA-256 of canonical JSON: sorted keys, compact separators, UTF-8."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ClientSpec:
    """One client to fingerprint.

    ``manifest_path`` is relative to ``services/evaluation`` (the partition
    manifest that owns the shard); ``materialized_dir`` is the client's
    ``datasets/materialized`` directory (``None`` skips the P1 cross-check).
    ``key`` is the name used across the federation, e.g. ``web/client-flask``.
    """

    key: str
    client_id: str
    manifest_path: str
    materialized_dir: Path | None = None


#: The six clients of every federated round (experiments/*/config.yaml):
#: (federation key, client_id, partition manifest, materialized subdir).
FEDERATION: tuple[tuple[str, str, str, str], ...] = (
    ("web/client-flask", "client-flask", "datasets/partitions/manifest.json", "client-flask"),
    ("web/client-requests", "client-requests", "datasets/partitions/manifest.json", "client-requests"),
    ("web/client-werkzeug", "client-werkzeug", "datasets/partitions/manifest.json", "client-werkzeug"),
    ("scientific/client-numpy", "client-numpy", "datasets/partitions/scientific/manifest.json",
     "scientific/client-numpy"),
    ("scientific/client-pandas", "client-pandas", "datasets/partitions/scientific/manifest.json",
     "scientific/client-pandas"),
    ("scientific/client-scikit-learn", "client-scikit-learn",
     "datasets/partitions/scientific/manifest.json", "scientific/client-scikit-learn"),
)


def federation_specs(root: Path) -> list[ClientSpec]:
    """:data:`FEDERATION` as specs; ``root`` is ``services/evaluation``."""
    materialized_root = root.parent.parent / "datasets" / "materialized"
    return [ClientSpec(key=k, client_id=c, manifest_path=m, materialized_dir=materialized_root / d)
            for k, c, m, d in FEDERATION]


def _file_entry(record) -> dict[str, Any]:
    actual = sha256_text(record.content)
    if actual != record.content_sha256:
        raise EvaluationError(
            f"{record.file_id}: content SHA-256 {actual[:12]}… does not match the recorded "
            f"{record.content_sha256[:12]}… — the shard has been modified"
        )
    return {
        "file_id": record.file_id,
        "relative_path": record.relative_path,
        "content_sha256": record.content_sha256,
        "num_lines": record.num_lines,
    }


def _materialized_check(
    mat_dir: Path, held_entries: Sequence[Mapping[str, Any]], kept_ids: set[str],
    *, seed: int, fraction: float,
) -> dict[str, Any]:
    """Compare P5's split with P1's materialized split (manifest + bytes on disk)."""
    manifest_path = mat_dir / "materialize_manifest.json"
    if not manifest_path.is_file():
        return {"checked": False, "reason": f"no materialize_manifest.json in {mat_dir.name}"}
    mat = json.loads(manifest_path.read_text(encoding="utf-8"))
    mat_held = {f["file_id"]: f["content_sha256"] for f in mat.get("held_out_files", [])}
    mat_kept = {f["file_id"] for f in mat.get("kept_files", [])}
    ours = {e["file_id"]: e["content_sha256"] for e in held_entries}

    on_disk_mismatch: list[str] = []
    for entry in held_entries:
        path = mat_dir / "held_out" / entry["relative_path"]
        if not path.is_file():
            on_disk_mismatch.append(f"missing: {entry['relative_path']}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry["content_sha256"]:
            on_disk_mismatch.append(f"bytes differ: {entry['relative_path']}")
    disk_files = sorted(p.relative_to(mat_dir / "held_out").as_posix()
                        for p in (mat_dir / "held_out").rglob("*") if p.is_file())
    # OS metadata (Finder's .DS_Store etc.) is not dataset content and is never
    # read by the example builder (``*.py`` only); listed, not failed.
    os_metadata = [p for p in disk_files if Path(p).name in _OS_METADATA]
    extra = sorted(set(disk_files) - {e["relative_path"] for e in held_entries} - set(os_metadata))

    return {
        "checked": True,
        "seed_matches": mat.get("seed") == seed,
        "fraction_matches": mat.get("held_out_fraction") == fraction,
        "held_out_ids_match": set(mat_held) == set(ours),
        "held_out_hashes_match": mat_held == ours,
        "kept_ids_match": mat_kept == kept_ids,
        "on_disk_held_out_match": not on_disk_mismatch and not extra,
        "on_disk_problems": on_disk_mismatch + [f"unexpected file: {p}" for p in extra],
        "ignored_os_metadata": os_metadata,
    }


def _client_entry(spec: ClientSpec, root: Path, *, seed: int, fraction: float,
                  example_config: InProjectConfig) -> dict[str, Any]:
    manifest = load_partition_manifest(root / spec.manifest_path)
    raw_manifest = json.loads((root / spec.manifest_path).read_text(encoding="utf-8"))
    records = load_shard_records(manifest, spec.client_id)
    if any(r.content is None for r in records):
        raise EvaluationError(f"{spec.client_id}: shard records carry no content")

    kept, held = split_held_out(records, client_id=spec.client_id, seed=seed, fraction=fraction)
    held_entries = [_file_entry(r) for r in held]
    kept_ids = {r.file_id for r in kept}
    kept_hashes = {r.content_sha256 for r in kept}

    # Leakage checks: by identity and by content (a copied file under another name).
    leakage = {
        "file_id_overlap": sorted({e["file_id"] for e in held_entries} & kept_ids),
        "content_overlap": sorted(e["file_id"] for e in held_entries
                                  if e["content_sha256"] in kept_hashes),
    }

    # Canonical example set (the D5 / edge config: <=60 examples, stride 7).
    examples = build_completion_examples(held, config=example_config)
    examples_sha = _canonical.examples_fingerprint(examples)
    dir_examples_sha = None
    if spec.materialized_dir is not None and (spec.materialized_dir / "held_out").is_dir():
        dir_examples = _canonical.collect_examples(
            spec.materialized_dir / "held_out",
            max_examples=example_config.max_examples_per_client, stride=example_config.stride)
        dir_examples_sha = _canonical.examples_fingerprint(dir_examples)

    shard_raw = next(s for s in raw_manifest["shards"] if s["client_id"] == spec.client_id)
    entry: dict[str, Any] = {
        "key": spec.key,
        "client_id": spec.client_id,
        "cluster_id": manifest.shard_for(spec.client_id).cluster_id,
        "partition_manifest": spec.manifest_path,
        "corpus_sha256": raw_manifest.get("corpus_sha256"),
        "shard_content_sha256": shard_raw.get("content_sha256"),
        "num_files_total": len(records),
        "num_kept": len(kept),
        "num_held_out": len(held_entries),
        "kept_file_ids_sha256": canonical_sha256(sorted(kept_ids)),
        "held_out_files": held_entries,
        "leakage": leakage,
        "examples": {
            "max_examples": example_config.max_examples_per_client,
            "stride": example_config.stride,
            "n_examples": len(examples),
            "examples_sha256": examples_sha,
            "directory_route_examples_sha256": dir_examples_sha,
        },
    }
    # The directory-route hash is a cross-check only: P1's materialized dir is
    # gitignored (absent in CI), so it must not change the fingerprint.
    hashed_examples = {k: v for k, v in entry["examples"].items()
                       if k != "directory_route_examples_sha256"}
    entry["client_fingerprint"] = canonical_sha256(
        {"key": entry["key"], "client_id": entry["client_id"], "corpus_sha256": entry["corpus_sha256"],
         "held_out_files": entry["held_out_files"], "examples": hashed_examples})
    entry["p1_materialized_check"] = (
        _materialized_check(spec.materialized_dir, held_entries, kept_ids, seed=seed, fraction=fraction)
        if spec.materialized_dir is not None else {"checked": False, "reason": "not requested"})
    return entry


def _verdict(entry: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    if entry["leakage"]["file_id_overlap"] or entry["leakage"]["content_overlap"]:
        problems.append(f"{entry['key']}: train/held-out leakage {entry['leakage']}")
    ex = entry["examples"]
    if ex["directory_route_examples_sha256"] not in (None, ex["examples_sha256"]):
        problems.append(f"{entry['key']}: shard route and P1 directory route give different example sets")
    mat = entry["p1_materialized_check"]
    if mat.get("checked"):
        for flag in ("seed_matches", "fraction_matches", "held_out_ids_match",
                     "held_out_hashes_match", "kept_ids_match", "on_disk_held_out_match"):
            if not mat[flag]:
                problems.append(f"{entry['key']}: P1 materialized split check failed: {flag}")
    if ex["n_examples"] == 0:
        problems.append(f"{entry['key']}: no usable completion examples")
    return problems


def build_heldout_manifest(
    clients: Sequence[ClientSpec],
    *,
    root: Path,
    seed: int = 20260616,
    fraction: float = 0.10,
    example_config: InProjectConfig | None = None,
) -> dict[str, Any]:
    """Fingerprint the held-out split of ``clients``. Deterministic; see module docstring."""
    example_config = example_config or InProjectConfig(seed=seed, held_out_fraction=fraction)
    entries = [_client_entry(c, root, seed=seed, fraction=fraction, example_config=example_config)
               for c in sorted(clients, key=lambda c: c.key)]
    split_config = {
        "function": "evaluation.partitions.materialize.split_held_out",
        "seed": seed,
        "held_out_fraction": fraction,
        "rule": "round(n*fraction) clamped to [1, n-1]; order by sha256(seed:client_id:file_id)",
    }
    hashed = {
        "manifest_version": HELDOUT_MANIFEST_VERSION,
        "split_config": split_config,
        "clients": {e["key"]: e["client_fingerprint"] for e in entries},
    }
    problems = [p for e in entries for p in _verdict(e)]
    return {
        "manifest_version": HELDOUT_MANIFEST_VERSION,
        "split_config": split_config,
        "datasets": sorted({(e["partition_manifest"], e["corpus_sha256"]) for e in entries}),
        "clients": entries,
        "manifest_sha256": canonical_sha256(hashed),
        "verdict": "PASS" if not problems else "FAIL",
        "problems": problems,
    }


def verify_heldout_manifest(recorded: Mapping[str, Any], rebuilt: Mapping[str, Any]) -> list[str]:
    """Differences between a recorded manifest and a fresh rebuild (empty = identical)."""
    diffs: list[str] = []
    if recorded.get("manifest_sha256") != rebuilt.get("manifest_sha256"):
        diffs.append(f"manifest_sha256 {recorded.get('manifest_sha256')} != {rebuilt.get('manifest_sha256')}")
    rec = {c["key"]: c["client_fingerprint"] for c in recorded.get("clients", [])}
    new = {c["key"]: c["client_fingerprint"] for c in rebuilt.get("clients", [])}
    for key in sorted(set(rec) | set(new)):
        if rec.get(key) != new.get(key):
            diffs.append(f"{key}: client fingerprint changed")
    return diffs
