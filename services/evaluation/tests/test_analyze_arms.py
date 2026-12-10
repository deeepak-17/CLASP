"""Tests for scripts/analyze_arms.py (synthetic scores; no model, no real results)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_arms as aa  # noqa: E402


def _arm(es_by_client: dict[str, list[float]]) -> dict:
    return {c: {f"{c}#{i}": (v, int(v == 1.0)) for i, v in enumerate(vals)} for c, vals in es_by_client.items()}


def test_table_macro_and_paired_gap():
    clients = aa.CLIENTS
    base = _arm({c: [0.2, 0.4, 0.6, 0.8] for c in clients})
    local = _arm({c: [0.3, 0.5, 0.7, 1.0] for c in clients})
    s = aa.summarize({"A": base, "B": local})
    assert s["table"][clients[0]]["A"]["edit_similarity"] == pytest.approx(0.5)
    assert s["macro"]["B"]["edit_similarity"] == pytest.approx(0.625)
    g = s["gaps"]["personalization_gain"][clients[0]]
    assert g["n_paired"] == 4
    assert g["edit_similarity"]["diff"] == pytest.approx(0.125)
    assert g["edit_similarity"]["excludes_zero"] is True        # every diff > 0
    assert "federation_gain" not in s["gaps"]                    # CLASP missing -> no gap


def test_gap_uses_only_shared_examples():
    c = aa.CLIENTS[0]
    base = _arm({c: [0.5, 0.5, 0.5]})
    local = {c: {f"{c}#0": (1.0, 1), "other": (0.0, 0)}}
    g = aa.summarize({"A": base, "B": local})["gaps"]["personalization_gain"][c]
    assert g["n_paired"] == 1 and g["edit_similarity"]["diff"] == pytest.approx(0.5)


def test_macro_needs_every_client():
    s = aa.summarize({"A": _arm({aa.CLIENTS[0]: [0.5]})})
    assert s["macro"]["A"] is None


def test_mock_results_are_refused(tmp_path):
    f = tmp_path / "mock.json"
    f.write_text(json.dumps({"provenance": "DEMO_TEST", "rows": []}))
    with pytest.raises(SystemExit, match="not a real model result"):
        aa.load_arm(f)


def test_loads_local_only_layout(tmp_path):
    key = aa.CLIENTS[0]
    f = tmp_path / "b.json"
    f.write_text(json.dumps({"provenance": "REAL", "clients": {key: {"in_project": {"rows": [
        {"example_id": "e1", "edit_similarity": 0.7, "exact_match": False}]}}}}))
    scores, meta = aa.load_arm(f)
    assert scores[key]["e1"] == (0.7, 0) and meta["provenance"] == "REAL"
