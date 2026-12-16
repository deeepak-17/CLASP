"""Unit tests for seed_stats.py (Dec 15): effect sizes, pairing, and the run-directory checks."""
from __future__ import annotations

import json
import shutil
import statistics
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import seed_stats as ss  # noqa: E402


def ev(em, es, ppl=2.0, items=None):
    items = items or [(f"f{i}.py", i, f"g{i}") for i in range(len(em))]
    return {"exact_match": statistics.fmean(em), "edit_similarity": statistics.fmean(es),
            "held_out_perplexity": ppl, "n_examples": len(em), "examples_sha256": "x",
            "predictions": [{"file": f, "line_no": ln, "gold": g, "pred": "p", "exact_match": bool(e),
                             "edit_similarity": s} for (f, ln, g), e, s in zip(items, em, es)]}


def test_dz_undefined_cases_are_reported_not_zero():
    assert ss.d_z([0.0, 0.0, 0.0]) == (None, "undefined: every paired difference is 0")
    dz, note = ss.d_z([0.5, 0.5])
    assert dz is None and "SD 0" in note
    assert ss.d_z([1.0])[0] is None
    dz, note = ss.d_z([1.0, 0.0, 1.0, 0.0])
    assert note == "" and dz == pytest.approx(0.5 / statistics.stdev([1, 0, 1, 0]))


def test_compare_is_b_minus_a_with_discordant_counts():
    a = ev([1, 0, 0, 1], [1.0, 0.2, 0.4, 1.0], ppl=3.0)
    b = ev([1, 1, 0, 0], [1.0, 1.0, 0.4, 0.5], ppl=2.5)
    r = ss.compare(a, b, "exact_match")
    assert r["diff"] == pytest.approx(0.0)
    assert (r["b_better"], r["a_better"]) == (1, 1)
    r = ss.compare(a, b, "edit_similarity")
    assert r["diff"] == pytest.approx((0.8 - 0.5) / 4)
    assert r["ci_lo"] <= r["diff"] <= r["ci_hi"]
    r = ss.compare(a, b, "perplexity")
    assert r["diff"] == pytest.approx(-0.5) and "ci_lo" not in r and "corpus-level" in r["ci_note"]


def test_all_zero_differences_give_a_degenerate_interval_with_a_note():
    a = ev([1, 0, 1], [0.5, 0.5, 0.5])
    r = ss.compare(a, a, "exact_match")
    assert (r["ci_lo"], r["ci_hi"]) == (0.0, 0.0) and "by construction" in r["ci_note"]
    assert r["d_z"] is None


def _fake_run(root: Path, seed: int, *, items_shift: int = 0):
    """A minimal saved run: identity, completion marker, round 0 and round 5 evals."""
    cfg = {"seed": seed, "clients": {"web/client-a": "web"}, "rounds": 5,
           "local_training": {"seed": 100 * seed}, "clustering": {"kmeans_seed": seed, "mode": None}}
    for arm in ss.ARMS:
        d = ss.seed_root(root, seed) / arm
        c = json.loads(json.dumps(cfg))
        c["clustering"]["mode"] = arm
        (d).mkdir(parents=True)
        (d / "run_identity.json").write_text(json.dumps(
            {"config": c, "config_sha256": f"{arm}{seed}", "matched_config_sha256": f"m{seed}"}))
        (d / "run_complete.json").write_text("{}")
        for t in (0, 5):
            e = d / f"round_{t}" / "eval"
            e.mkdir(parents=True)
            (e / "DONE.json").write_text("{}")
            items = [(f"f{i + items_shift * (t == 5)}.py", i, "g") for i in range(4)]
            (e / "client-a.json").write_text(json.dumps(ev([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2], items=items)))


def test_unpaired_examples_are_refused(tmp_path, monkeypatch):
    _fake_run(tmp_path, 0, items_shift=1)       # round 5 scored different problems
    monkeypatch.setattr(sys, "argv", ["seed_stats.py", "--results", str(tmp_path), "--seeds", "0",
                                      "--report", str(tmp_path / "r.md")])
    assert ss.main() == 2


def test_partial_when_a_seed_is_missing(tmp_path, monkeypatch):
    _fake_run(tmp_path, 0)
    monkeypatch.setattr(sys, "argv", ["seed_stats.py", "--results", str(tmp_path), "--seeds", "0,1",
                                      "--report", str(tmp_path / "r.md")])
    assert ss.main() == 0
    out = json.loads((tmp_path / "stats" / "seed_stats.json").read_text())
    assert out["status"] == "PARTIAL" and out["seeds_missing"] == [1]
    assert all("seed_mean_diff" not in r for r in out["across_seeds"])
    assert "PARTIAL" in (tmp_path / "r.md").read_text(encoding="utf-8")
