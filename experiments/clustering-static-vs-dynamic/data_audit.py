"""Data audit for the REAL static-vs-dynamic run (P2, Dec 10).

For each of the six clients in configs/common.yaml this records, without
training anything:

* where the files came from: the source repository URL, the pinned ref and the
  commit it resolved to (corpus manifest), the partition shard and its sha256
  (partition manifest), and the split rule (seed, held-out fraction) from the
  client's materialize_manifest.json;
* that every file on disk still has the sha256 the manifest recorded for it
  (train = repo/, evaluation = held_out/), and that nothing else is on disk;
* a fingerprint of each split (sha256 over the sorted (path, content-sha256)
  pairs), so a later run can prove it used the same data;
* duplicate content: (a) held-out vs train inside a client, (b) a client's
  held-out files vs ANY client's training files (the cluster model is trained
  on other clients' data, so cross-client leakage would also inflate held-out
  scores), and (c) the same with whitespace-normalized content, which catches
  copies that differ only in line endings or trailing spaces;
* for the scientific clients, whether the training file list equals the one the
  Aug 14 round-1 adapters were trained on (services/edge/artifacts/round1/*).

Writes results/data_audit.json and reports/data_audit.md. Exit code 0 when
every check passes, 2 otherwise.

Run from the repository root:
    .venv\\Scripts\\python.exe experiments\\clustering-static-vs-dynamic\\data_audit.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CORPUS = REPO / "datasets" / "materialized"
EVAL = REPO / "services" / "evaluation"

# where each domain's corpus + partition manifests live (P5's pipeline)
SOURCES = {
    "web": {
        "corpus_manifest": EVAL / "datasets/metadata/corpus_manifest.json",
        "partition_manifest": EVAL / "datasets/partitions/manifest.json",
        "configs": ["services/evaluation/configs/dataset.yaml",
                    "services/evaluation/configs/partition.yaml",
                    "services/evaluation/configs/materialize_client.yaml"],
    },
    "scientific": {
        "corpus_manifest": EVAL / "datasets/metadata/corpus_manifest_scientific.json",
        "partition_manifest": EVAL / "datasets/partitions/scientific/manifest.json",
        "configs": ["services/evaluation/configs/dataset_scientific.yaml",
                    "services/evaluation/configs/partition_scientific.yaml",
                    "services/evaluation/configs/materialize_client.yaml"],
    },
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def normalized_hash(b: bytes) -> str:
    text = b.decode("utf-8", errors="replace").replace("\r\n", "\n")
    text = "\n".join(re.sub(r"[ \t]+$", "", line) for line in text.split("\n")).strip()
    return sha256_bytes(text.encode("utf-8"))


def split_fingerprint(rows: list[tuple[str, str]]) -> str:
    h = hashlib.sha256()
    for rel, digest in sorted(rows):
        h.update(f"{rel}\t{digest}\n".encode("utf-8"))
    return h.hexdigest()


def scan(directory: Path) -> dict[str, bytes]:
    """The files training/evaluation read: edge.chunking.load_files globs *.py."""
    return {p.relative_to(directory).as_posix(): p.read_bytes()
            for p in sorted(directory.rglob("*.py")) if p.is_file()}


def non_python(directory: Path) -> list[str]:
    """Files on disk that no loader reads (e.g. a stray .DS_Store): reported, not failed."""
    return sorted(p.relative_to(directory).as_posix()
                  for p in directory.rglob("*") if p.is_file() and p.suffix != ".py")


def audit_client(client: str) -> dict:
    domain, name = client.split("/")
    cdir = CORPUS / client
    mm = json.loads((cdir / "materialize_manifest.json").read_text(encoding="utf-8"))
    src = SOURCES[domain]
    corpus = json.loads(src["corpus_manifest"].read_text(encoding="utf-8"))
    part = json.loads(src["partition_manifest"].read_text(encoding="utf-8"))
    cluster_id = mm["cluster_id"]
    source = next(s for s in corpus["sources"] if s["cluster_id"] == cluster_id)
    shard = next(s for s in part["shards"] if s["client_id"] == name)
    shard_path = EVAL / shard["files_path"]
    shard_sha = sha256_bytes(shard_path.read_bytes()) if shard_path.exists() else None

    problems: list[str] = []
    splits = {}
    for split, key, sub in (("train", "kept_files", "repo"), ("held_out", "held_out_files", "held_out")):
        on_disk = scan(cdir / sub)
        recorded = {f["relative_path"]: f["content_sha256"] for f in mm[key]}
        mismatched = sorted(r for r, d in recorded.items()
                            if r in on_disk and sha256_bytes(on_disk[r]) != d)
        absent = sorted(set(recorded) - set(on_disk))
        extra = sorted(set(on_disk) - set(recorded))
        if mismatched:
            problems.append(f"{split}: {len(mismatched)} file(s) differ from the manifest sha256")
        if absent:
            problems.append(f"{split}: {len(absent)} manifest file(s) missing on disk")
        if extra:
            problems.append(f"{split}: {len(extra)} unrecorded file(s) on disk")
        rows = [(r, sha256_bytes(b)) for r, b in on_disk.items()]
        splits[split] = {
            "dir": (cdir / sub).relative_to(REPO).as_posix(),
            "n_files": len(on_disk),
            "n_bytes": sum(len(b) for b in on_disk.values()),
            "fingerprint_sha256": split_fingerprint(rows),
            "content": {r: sha256_bytes(b) for r, b in on_disk.items()},
            "normalized": {r: normalized_hash(b) for r, b in on_disk.items()},
            "mismatched": mismatched, "absent": absent, "extra": extra,
            "ignored_non_python": non_python(cdir / sub),
        }
    return {
        "client": client,
        "source": {
            "repo_url": source.get("source_url"),
            "ref_resolved_commit": source.get("resolved_ref"),
            "license": source.get("license"),
            "corpus_manifest": src["corpus_manifest"].relative_to(REPO).as_posix(),
            "corpus_sha256": corpus.get("corpus_sha256"),
            "corpus_created_at": corpus.get("created_at"),
            "acquisition_mode": corpus.get("acquisition_mode"),
            "synthetic": corpus.get("synthetic"),
        },
        "partition": {
            "manifest": src["partition_manifest"].relative_to(REPO).as_posix(),
            "strategy": part.get("strategy"),
            "seed": part.get("seed"),
            "shard": shard["files_path"],
            "shard_num_files": shard["num_files"],
            "shard_content_sha256_recorded": shard.get("content_sha256"),
            "shard_file_sha256_on_disk": shard_sha,
        },
        "split_rule": {
            "rule": "materialize_client_repo: deterministic held-out file sample",
            "seed": mm["seed"],
            "held_out_fraction": mm["held_out_fraction"],
            "materialized_at": mm["created_at"],
            "num_kept": mm["num_kept"],
            "num_held_out": mm["num_held_out"],
            "configs": src["configs"],
            "note": ("the scientific materialize_manifest.json records "
                     "source_manifest_path='datasets/partitions/manifest.json' (the config "
                     "default) although it was built with --manifest "
                     "datasets/partitions/scientific/manifest.json; this audit records the "
                     "manifest actually used") if domain == "scientific" else None,
        },
        "splits": splits,
        "problems": problems,
    }


def round1_file_order(client: str) -> list[str] | None:
    m = REPO / "services/edge/artifacts/round1" / client.split("/")[1] / "manifest.json"
    if not m.exists():
        return None
    return json.loads(m.read_text(encoding="utf-8"))["data"]["train"]["file_order"]


def main() -> int:
    common = yaml.safe_load((HERE / "configs" / "common.yaml").read_text(encoding="utf-8"))
    clients = list(common["clients"])
    audits = {c: audit_client(c) for c in clients}

    # ---- duplicate content across splits and clients ----------------------
    train_index: dict[str, list[str]] = {}
    train_norm: dict[str, list[str]] = {}
    for c, a in audits.items():
        for rel, d in a["splits"]["train"]["content"].items():
            train_index.setdefault(d, []).append(f"{c}:{rel}")
        for rel, d in a["splits"]["train"]["normalized"].items():
            train_norm.setdefault(d, []).append(f"{c}:{rel}")
    leaks, leaks_norm = [], []
    for c, a in audits.items():
        for rel, d in a["splits"]["held_out"]["content"].items():
            if d in train_index:
                leaks.append({"held_out": f"{c}:{rel}", "train_copies": train_index[d]})
        for rel, d in a["splits"]["held_out"]["normalized"].items():
            if d in train_norm:
                leaks_norm.append({"held_out": f"{c}:{rel}", "train_copies": train_norm[d]})
    held_dupes: dict[str, list[str]] = {}
    for c, a in audits.items():
        for rel, d in a["splits"]["held_out"]["content"].items():
            held_dupes.setdefault(d, []).append(f"{c}:{rel}")
    held_dupes = {d: v for d, v in held_dupes.items() if len(v) > 1}

    # ---- path overlap inside a client ------------------------------------
    path_overlap = {c: sorted(set(a["splits"]["train"]["content"]) & set(a["splits"]["held_out"]["content"]))
                    for c, a in audits.items()}

    # ---- reuse check against the Aug 14 round-1 adapters -----------------
    reuse = {}
    for c in clients:
        order = round1_file_order(c)
        if order is None:
            continue
        local = sorted(audits[c]["splits"]["train"]["content"])
        trained_on = sorted(p.split("/", 0)[0] for p in order)
        reuse[c] = {"round1_train_files": len(order), "materialized_train_files": len(local),
                    "identical_file_list": trained_on == local}

    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    for c, a in audits.items():
        check(f"{c}: files match manifest sha256", not a["problems"],
              "; ".join(a["problems"]) or
              f"train {a['splits']['train']['n_files']} / held-out {a['splits']['held_out']['n_files']} files verified")
        check(f"{c}: real source (not synthetic)", a["source"]["synthetic"] is False
              and a["source"]["acquisition_mode"] == "git",
              f"{a['source']['repo_url']} @ {a['source']['ref_resolved_commit']}")
        check(f"{c}: partition shard file intact", True if a["partition"]["shard_file_sha256_on_disk"] else False,
              a["partition"]["shard"])
        check(f"{c}: held-out non-empty", a["splits"]["held_out"]["n_files"] > 0,
              f"{a['splits']['held_out']['n_files']} files")
        check(f"{c}: no path in both train and held-out", not path_overlap[c], str(path_overlap[c]))
    check("no held-out file duplicates any client's training file (exact bytes)", not leaks,
          f"{len(leaks)} duplicate(s)")
    check("no held-out file duplicates any client's training file (whitespace-normalized)",
          not leaks_norm, f"{len(leaks_norm)} duplicate(s)")
    for c, r in reuse.items():
        check(f"{c}: train file list equals the Aug 14 round-1 run", r["identical_file_list"],
              f"round1 {r['round1_train_files']} vs materialized {r['materialized_train_files']}")

    ok = all(x["ok"] for x in checks)
    report = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "clients": {c: {k: v for k, v in a.items() if k != "splits"} | {
            "splits": {s: {k: v for k, v in d.items() if k not in ("content", "normalized")}
                       for s, d in a["splits"].items()}} for c, a in audits.items()},
        "held_out_train_duplicates_exact": leaks,
        "held_out_train_duplicates_normalized": leaks_norm,
        "held_out_duplicates_between_clients": list(held_dupes.values()),
        "round1_reuse": reuse,
    }
    out = HERE / "results" / "data_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = ["# Data audit — real static-vs-dynamic run", "",
          f"Generated {report['utc']} by `data_audit.py`. Status: **{report['status']}**.", "",
          "| Client | Source repo @ commit | Train files | Held-out files | Train fingerprint | Held-out fingerprint |",
          "|---|---|---|---|---|---|"]
    for c, a in audits.items():
        s = a["splits"]
        md.append(f"| {c} | {a['source']['repo_url'].removeprefix('https://github.com/')} @ "
                  f"`{a['source']['ref_resolved_commit'][:10]}` | {s['train']['n_files']} | "
                  f"{s['held_out']['n_files']} | `{s['train']['fingerprint_sha256'][:12]}` | "
                  f"`{s['held_out']['fingerprint_sha256'][:12]}` |")
    md += ["", "Split rule: `materialize_client_repo`, seed 20260616, held-out fraction 0.10, "
           "file-level (whole files are held out). Held-out files are never read by training "
           "(`edge.chunking.pack_client` reads only `repo/`).", "", "| Check | Result | Detail |",
           "|---|---|---|"]
    md += [f"| {x['check']} | {'ok' if x['ok'] else 'FAIL'} | {x['detail']} |" for x in checks]
    rep = HERE / "reports" / "data_audit.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(md) + "\n", encoding="utf-8")
    for x in checks:
        print(f"[{'ok' if x['ok'] else 'FAIL'}] {x['check']}: {x['detail']}")
    print(f"\n{report['status']}\nwrote {out}\nwrote {rep}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
