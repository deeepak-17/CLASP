"""Tests for the FedProx mu sweep driver (CPU only; training and eval are mocked).

The server-step tests use real tiny adapters and P2's aggregation, so they check
the round-to-round chaining math, not a stand-in for it.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edge.merge import composite_delta, delta_weights, load_adapter, save_adapter  # noqa: E402
from run_point import (  # noqa: E402
    eval_command,
    run_point,
    server_step,
    spec_from_config,
    summarize,
    train_command,
)

R, IN_F, OUT_F = 2, 32, 24
PREFIXES = ["base_model.model.model.layers.0.self_attn.q_proj",
            "base_model.model.model.layers.0.self_attn.v_proj"]
CONFIG = {
    "rounds": 3, "rank": 16, "max_steps": 200, "seq_len": 1024, "lr": 1e-3,
    "train_alpha": 0.5, "eval_beta": 1.0, "corpus_root": "datasets/materialized",
    "clusters": {"web": ["web/client-flask", "web/client-requests"],
                 "scientific": ["scientific/client-numpy"]},
}


def _spec(tmp_path, **over):
    return spec_from_config({**CONFIG, **over}, mu=0.01, seed=1, out_dir=tmp_path / "out")


def _cfg(r=R):
    return {"peft_type": "LORA", "r": r, "lora_alpha": r, "lora_dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
            "base_model_name_or_path": "deepseek-ai/deepseek-coder-1.3b-base",
            "use_rslora": False, "use_dora": False, "fan_in_fan_out": False,
            "lora_bias": False, "inference_mode": True, "task_type": "CAUSAL_LM",
            "rank_pattern": {}, "alpha_pattern": {}}


def _adapter(path: Path, seed: int) -> Path:
    gen = torch.Generator().manual_seed(seed)
    sd = {}
    for p in PREFIXES:
        sd[f"{p}.lora_A.weight"] = torch.randn(R, IN_F, generator=gen) * 0.1
        sd[f"{p}.lora_B.weight"] = torch.randn(OUT_F, R, generator=gen) * 0.1
    save_adapter(path, sd, _cfg())
    return path


# --------------------------------------------------------------------------- config
def test_spec_reads_clients_in_cluster_order(tmp_path):
    spec = _spec(tmp_path)

    assert spec.clients == ("web/client-flask", "web/client-requests", "scientific/client-numpy")
    assert spec.cluster_of("web/client-requests") == "web"
    assert (spec.mu, spec.seed, spec.rounds) == (0.01, 1, 3)


@pytest.mark.parametrize("bad, match", [
    ({"max_steps": 150}, "max_steps"),
    ({"rounds": 0}, "rounds"),
    ({"train_alpha": 0.0}, "train_alpha"),
    ({"clusters": {}}, "clusters"),
])
def test_spec_rejects_configs_the_trainer_cannot_honour(tmp_path, bad, match):
    with pytest.raises(ValueError, match=match):
        _spec(tmp_path, **bad)


def test_negative_mu_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="mu"):
        spec_from_config(CONFIG, mu=-0.1, seed=0, out_dir=tmp_path)


# --------------------------------------------------------------------------- commands
def test_round_one_trains_on_the_bare_base(tmp_path):
    spec = _spec(tmp_path)

    cmd = train_command(spec, "web/client-flask", round_no=1, cluster_dir=None)

    assert "--cluster-adapter" not in cmd
    assert cmd[cmd.index("--fedprox-mu") + 1] == "0.01"
    assert cmd[cmd.index("--seed") + 1] == "1"
    assert cmd[cmd.index("--out-dir") + 1] == str(spec.out_dir / "round1" / "clients")
    assert "--budget-plan" not in cmd and "--max-steps" not in cmd


def test_later_rounds_train_on_the_previous_cluster_at_train_alpha(tmp_path):
    spec = _spec(tmp_path)
    prev = spec.out_dir / "round1" / "cluster-web"

    cmd = train_command(spec, "web/client-flask", round_no=2, cluster_dir=prev)

    assert cmd[cmd.index("--cluster-adapter") + 1] == str(prev)
    assert cmd[cmd.index("--alpha") + 1] == "0.5"


def test_eval_scores_the_client_on_the_cluster_it_trained_against(tmp_path):
    spec = _spec(tmp_path)
    cluster = tmp_path / "c"
    client = tmp_path / "k"

    cmd = eval_command(spec, "web/client-flask", cluster, client, alpha=0.5)

    assert cmd[cmd.index("--alpha") + 1] == "0.5"
    assert cmd[cmd.index("--beta") + 1] == "1.0"
    assert cmd[cmd.index("--cluster-adapter") + 1] == str(cluster)
    assert cmd[cmd.index("--client-adapter") + 1] == str(client)
    assert cmd[cmd.index("--out-dir") + 1] == str(spec.out_dir / "eval" / "client-flask")


# --------------------------------------------------------------------------- server step
def test_round_one_server_step_is_the_weighted_average(tmp_path):
    a, b = _adapter(tmp_path / "a", 1), _adapter(tmp_path / "b", 2)
    out = tmp_path / "cluster"

    stats = server_step(None, [a, b], [1.0, 3.0], alpha=0.5, rank=16, out=out)

    got = delta_weights(*load_adapter(out))
    want = composite_delta([(*load_adapter(a), 0.25), (*load_adapter(b), 0.75)])
    assert stats["update_rule"] == "average"
    for k in want:
        assert torch.allclose(got[k], want[k], atol=1e-5)


def test_later_server_step_adds_residuals_over_alpha_to_the_previous_cluster(tmp_path):
    start = _adapter(tmp_path / "start", 7)
    a, b = _adapter(tmp_path / "a", 1), _adapter(tmp_path / "b", 2)
    out = tmp_path / "cluster"

    stats = server_step(start, [a, b], [1.0, 1.0], alpha=0.5, rank=16, out=out)

    # dW_new = dW_start + (1/alpha) * sum_k w_k dW_k, w normalised: 1 + 0.5/0.5 each
    got = delta_weights(*load_adapter(out))
    want = composite_delta([(*load_adapter(start), 1.0),
                            (*load_adapter(a), 1.0), (*load_adapter(b), 1.0)])
    assert stats["update_rule"] == "fedprox_cumulative"
    for k in want:
        assert torch.allclose(got[k], want[k], atol=1e-4)


# --------------------------------------------------------------------------- summary
def test_summarize_means_over_clients_and_keeps_each_client():
    per_client = {
        "web/client-flask": {"edit_similarity": 0.4, "exact_match": 0.1, "perplexity": 2.0,
                             "n_examples": 60},
        "web/client-requests": {"edit_similarity": 0.6, "exact_match": 0.3, "perplexity": 3.0,
                                "n_examples": 20},
    }

    out = summarize(per_client)

    assert out["in_project"]["edit_similarity"] == pytest.approx(0.5)
    assert out["in_project"]["exact_match"] == pytest.approx(0.2)
    assert out["in_project"]["perplexity"] == pytest.approx(2.5)
    assert out["in_project"]["n_examples"] == 80
    assert out["per_client"] == per_client


def test_summarize_refuses_an_empty_round():
    with pytest.raises(ValueError, match="no client"):
        summarize({})


# --------------------------------------------------------------------------- driver
class FakeRunner:
    """Stands in for training and eval: writes what the real CLIs would write."""

    def __init__(self, fail_on: str | None = None):
        self.calls: list[list[str]] = []
        self.fail_on = fail_on
        self.seed = 0

    def __call__(self, cmd: list[str]) -> int:
        self.calls.append(cmd)
        if self.fail_on and self.fail_on in " ".join(cmd):
            return 3
        out = Path(cmd[cmd.index("--out-dir") + 1])
        if "edge.train_client" in cmd:
            name = cmd[cmd.index("--client") + 1].split("/")[-1]
            self.seed += 1
            _adapter(out / name / "adapter", self.seed)
            (out / name / "manifest.json").write_text(json.dumps({"train": {"n_chunks": 10}}))
        else:
            out.mkdir(parents=True, exist_ok=True)
            metrics = {"in_project": {"edit_similarity": 0.5, "exact_match": 0.2,
                                      "perplexity": 2.0, "n_examples": 60}}
            (out / "metrics.json").write_text(json.dumps(metrics))
        return 0


def test_run_point_chains_rounds_and_writes_the_run_metrics(tmp_path):
    spec = _spec(tmp_path, rank=R)  # fake clients are rank R; real ones match config rank
    runner = FakeRunner()

    code = run_point(spec, runner=runner)

    assert code == 0
    trains = [c for c in runner.calls if "edge.train_client" in c]
    assert len(trains) == 3 * len(spec.clients)
    round3 = [c for c in trains if str(spec.out_dir / "round3") in " ".join(c)]
    assert all(str(spec.out_dir / "round2" / "cluster-") in " ".join(c) for c in round3)
    for r in (1, 2, 3):
        assert (spec.out_dir / f"round{r}" / "cluster-web" / "adapter_config.json").exists()
    metrics = json.loads((spec.out_dir / "metrics.json").read_text())
    assert metrics["in_project"]["edit_similarity"] == pytest.approx(0.5)
    assert len(metrics["per_client"]) == 3
    assert metrics["mu"] == 0.01 and metrics["rounds"] == 3 and metrics["dp"] is False


def test_run_point_stops_at_the_first_failed_step(tmp_path):
    spec = _spec(tmp_path)
    runner = FakeRunner(fail_on="client-requests")

    code = run_point(spec, runner=runner)

    assert code == 3
    assert not (spec.out_dir / "metrics.json").exists()
    assert not (spec.out_dir / "round1" / "cluster-web").exists()
