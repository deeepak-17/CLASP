"""Tests for the P4 sweep analysis: result store -> alpha/beta grid and mu curve."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sweep_tables import (  # noqa: E402
    alpha_beta_grid,
    collect_points,
    main,
    mu_curve,
)


def _run(store: Path, experiment: str, run_id: str, point: dict, *,
         status: str = "completed", metrics: dict | None = None) -> None:
    run_dir = store / "runs" / experiment / run_id
    (run_dir / "outputs").mkdir(parents=True)
    record = {"experiment": experiment, "run_id": run_id, "status": status, "point": point}
    (run_dir / "run.json").write_text(json.dumps(record))
    if metrics is not None:
        payload = {"in_project": {"edit_similarity": metrics["es"], "exact_match": metrics["em"],
                                  "perplexity": metrics["ppl"], "n_examples": 60}}
        (run_dir / "outputs" / "metrics.json").write_text(json.dumps(payload))


def _m(es: float, em: float = 0.1, ppl: float = 2.0) -> dict:
    return {"es": es, "em": em, "ppl": ppl}


def test_collect_points_joins_point_and_in_project_metrics(tmp_path):
    _run(tmp_path, "ab", "r1", {"alpha": 0.5, "beta": 1.0, "client": "web/client-flask"},
         metrics=_m(0.42))

    rows, skipped = collect_points(tmp_path, "ab")

    assert skipped == []
    assert rows == [{"alpha": 0.5, "beta": 1.0, "client": "web/client-flask", "seed": None,
                     "edit_similarity": 0.42, "exact_match": 0.1, "perplexity": 2.0}]


def test_collect_points_reports_failed_and_metricless_runs_instead_of_dropping_silently(tmp_path):
    _run(tmp_path, "ab", "ok", {"alpha": 0.0, "beta": 0.0}, metrics=_m(0.3))
    _run(tmp_path, "ab", "failed", {"alpha": 1.0, "beta": 0.0}, status="failed", metrics=_m(0.9))
    _run(tmp_path, "ab", "nometrics", {"alpha": 1.0, "beta": 1.0})

    rows, skipped = collect_points(tmp_path, "ab")

    assert [r["alpha"] for r in rows] == [0.0]
    assert sorted(skipped) == ["failed (status failed)", "nometrics (no outputs/metrics.json)"]


def test_collect_points_returns_nothing_for_an_experiment_with_no_runs(tmp_path):
    assert collect_points(tmp_path, "missing") == ([], [])


def test_alpha_beta_grid_averages_over_clients_per_cell():
    rows = [
        {"alpha": 0.5, "beta": 1.0, "client": "a", "edit_similarity": 0.4},
        {"alpha": 0.5, "beta": 1.0, "client": "b", "edit_similarity": 0.6},
        {"alpha": 0.0, "beta": 0.0, "client": "a", "edit_similarity": 0.2},
    ]

    grid = alpha_beta_grid(rows, "edit_similarity")

    assert grid == [
        {"alpha": 0.0, "beta": 0.0, "mean": 0.2, "n": 1},
        {"alpha": 0.5, "beta": 1.0, "mean": pytest.approx(0.5), "n": 2},
    ]


def test_mu_curve_gives_mean_and_sample_std_across_seeds():
    rows = [
        {"mu": 0.01, "seed": 0, "edit_similarity": 0.40},
        {"mu": 0.01, "seed": 1, "edit_similarity": 0.50},
        {"mu": 0.0, "seed": 0, "edit_similarity": 0.30},
    ]

    curve = mu_curve(rows, "edit_similarity")

    assert curve[0] == {"mu": 0.0, "mean": 0.3, "std": 0.0, "n": 1}
    assert curve[1]["mu"] == 0.01
    assert curve[1]["mean"] == pytest.approx(0.45)
    assert curve[1]["std"] == pytest.approx(0.0707107, rel=1e-5)
    assert curve[1]["n"] == 2


def test_unknown_metric_is_rejected():
    with pytest.raises(ValueError, match="metric"):
        alpha_beta_grid([], "bleu")


def test_cli_writes_the_alpha_beta_csv(tmp_path):
    store = tmp_path / "store"
    _run(store, "alpha-beta-sweep", "r1", {"alpha": 1.0, "beta": 0.5, "client": "x"},
         metrics=_m(0.7))
    out = tmp_path / "ab.csv"

    code = main(["alpha-beta", "--store", str(store), "--out", str(out)])

    assert code == 0
    with out.open() as f:
        assert list(csv.DictReader(f)) == [{"alpha": "1.0", "beta": "0.5", "mean": "0.7", "n": "1"}]


def test_cli_fails_when_the_store_has_no_completed_runs(tmp_path, capsys):
    code = main(["mu", "--store", str(tmp_path), "--out", str(tmp_path / "mu.csv")])

    assert code == 1
    assert "no completed runs" in capsys.readouterr().err
