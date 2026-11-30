"""Tests for the held-out split manifest (heldout_manifest.py), the base-model
evaluation pipeline (base_model_eval.py) and the transformers client's prompt
truncation. Model-free except the last class, which is skipped without torch."""

from __future__ import annotations

import copy
import importlib.util
import json

import pytest

from evaluation import completion as canonical
from evaluation.eval_harness.base_model_eval import (
    allocate,
    client_examples,
    environment_info,
    sample_fingerprint,
    score_sample,
    select_stratified_sample,
)
from evaluation.eval_harness.heldout_manifest import (
    FEDERATION,
    ClientSpec,
    build_heldout_manifest,
    canonical_sha256,
    verify_heldout_manifest,
)
from evaluation.eval_harness.in_project import InProjectConfig
from evaluation.interfaces.contracts import (
    AdapterKind,
    AdapterRef,
    BenchmarkName,
    EvalResult,
    InProjectMetrics,
)
from evaluation.interfaces.edge_client import MockEdgeInferenceClient
from evaluation.interfaces.validation import validate_document
from evaluation.utils.errors import EvaluationError
from evaluation.utils.paths import project_paths

ROOT = project_paths().root
WEB = [ClientSpec(key=k, client_id=c, manifest_path=m) for k, c, m, _ in FEDERATION if k.startswith("web/")]


# ---------------------------------------------------------------------------
# Held-out manifest
# ---------------------------------------------------------------------------
class TestCanonicalHash:
    def test_key_order_does_not_matter(self) -> None:
        assert canonical_sha256({"a": 1, "b": [1, 2]}) == canonical_sha256({"b": [1, 2], "a": 1})

    def test_content_matters(self) -> None:
        assert canonical_sha256({"a": 1}) != canonical_sha256({"a": 2})


@pytest.fixture(scope="module")
def manifest() -> dict:
    return build_heldout_manifest(WEB, root=ROOT)


class TestHeldoutManifest:
    def test_passes_on_the_real_split(self, manifest) -> None:
        assert manifest["verdict"] == "PASS", manifest["problems"]

    def test_hash_is_reproducible(self, manifest) -> None:
        again = build_heldout_manifest(list(reversed(WEB)), root=ROOT)
        assert again["manifest_sha256"] == manifest["manifest_sha256"]
        assert verify_heldout_manifest(manifest, again) == []

    def test_no_leakage(self, manifest) -> None:
        for client in manifest["clients"]:
            assert client["leakage"] == {"file_id_overlap": [], "content_overlap": []}
            assert client["num_held_out"] >= 1 and client["num_kept"] >= 1

    def test_split_config_recorded(self, manifest) -> None:
        assert manifest["split_config"]["seed"] == 20260616
        assert manifest["split_config"]["held_out_fraction"] == 0.10

    def test_examples_match_the_canonical_route(self, manifest) -> None:
        cfg = InProjectConfig()
        for client in manifest["clients"]:
            pool = client_examples(client["key"], client["client_id"], client["partition_manifest"],
                                   root=ROOT, config=cfg)
            assert canonical.examples_fingerprint(pool) == client["examples"]["examples_sha256"]

    def test_different_seed_changes_the_hash(self, manifest) -> None:
        other = build_heldout_manifest(WEB, root=ROOT, seed=1)
        assert other["manifest_sha256"] != manifest["manifest_sha256"]

    def test_verify_detects_a_changed_client(self, manifest) -> None:
        tampered = copy.deepcopy(manifest)
        tampered["clients"][0]["client_fingerprint"] = "0" * 64
        tampered["manifest_sha256"] = "0" * 64
        diffs = verify_heldout_manifest(tampered, manifest)
        assert any("manifest_sha256" in d for d in diffs)
        assert any(manifest["clients"][0]["key"] in d for d in diffs)

    def test_recorded_manifest_still_matches(self) -> None:
        """The committed manifest must equal a fresh rebuild of the same clients."""
        path = ROOT / "results/heldout_split/heldout_manifest_v1.json"
        if not path.is_file():
            pytest.skip("held-out manifest not built")
        recorded = json.loads(path.read_text(encoding="utf-8"))
        rebuilt_web = {c["key"]: c["client_fingerprint"]
                       for c in build_heldout_manifest(WEB, root=ROOT)["clients"]}
        for client in recorded["clients"]:
            if client["key"] in rebuilt_web:
                assert client["client_fingerprint"] == rebuilt_web[client["key"]]

    def test_tampered_shard_content_fails_loudly(self, tmp_path) -> None:
        """A shard whose text no longer matches its recorded hash must raise."""
        src = json.loads((ROOT / "datasets/partitions/manifest.json").read_text(encoding="utf-8"))
        shard = next(s for s in src["shards"] if s["client_id"] == "client-requests")
        rows = [json.loads(line) for line in (ROOT / shard["files_path"]).read_text(
            encoding="utf-8").splitlines() if line.strip()]
        for row in rows:
            row["content"] += "\n# tampered\n"
        (tmp_path / "datasets").mkdir()
        shard_path = tmp_path / "datasets" / "client-requests.jsonl"
        shard_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        manifest = dict(src, shards=[dict(shard, files_path=str(shard_path))], num_clients=1,
                        num_clusters=1, total_files=len(rows), cluster_ids=[shard["cluster_id"]])
        (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        spec = ClientSpec(key="web/client-requests", client_id="client-requests",
                          manifest_path=str(tmp_path / "manifest.json"))
        with pytest.raises(EvaluationError, match="does not match"):
            build_heldout_manifest([spec], root=ROOT)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
class TestAllocate:
    def test_even_split(self) -> None:
        assert allocate(6, {"a": 10, "b": 10, "c": 10}) == {"a": 2, "b": 2, "c": 2}

    def test_remainder_goes_in_key_order(self) -> None:
        assert allocate(50, {k: 60 for k in "abcdef"}) == {"a": 9, "b": 9, "c": 8, "d": 8, "e": 8, "f": 8}

    def test_short_pool_shortfall_is_redistributed(self) -> None:
        alloc = allocate(50, {"a": 60, "b": 5, "c": 60, "d": 60, "e": 60, "f": 60})
        assert alloc["b"] == 5 and sum(alloc.values()) == 50

    def test_rejects_impossible_requests(self) -> None:
        with pytest.raises(EvaluationError):
            allocate(11, {"a": 5, "b": 5})
        with pytest.raises(EvaluationError):
            allocate(0, {"a": 5})


@pytest.fixture(scope="module")
def web_pools() -> dict:
    cfg = InProjectConfig()
    return {s.key: client_examples(s.key, s.client_id, s.manifest_path, root=ROOT, config=cfg) for s in WEB}


class TestStratifiedSample:
    def test_deterministic(self, web_pools) -> None:
        a = select_stratified_sample(web_pools, 20, seed=20260616)
        b = select_stratified_sample(web_pools, 20, seed=20260616)
        assert sample_fingerprint(a) == sample_fingerprint(b)

    def test_size_and_coverage(self, web_pools) -> None:
        sample = select_stratified_sample(web_pools, 20, seed=20260616)
        assert len(sample) == 20
        assert {s.client_key for s in sample} == set(web_pools)

    def test_members_come_from_the_pools(self, web_pools) -> None:
        for s in select_stratified_sample(web_pools, 20, seed=20260616):
            assert s.example in web_pools[s.client_key]

    def test_seed_changes_membership(self, web_pools) -> None:
        a = select_stratified_sample(web_pools, 20, seed=1)
        b = select_stratified_sample(web_pools, 20, seed=2)
        assert sample_fingerprint(a) != sample_fingerprint(b)


# ---------------------------------------------------------------------------
# Inference, metrics, serialization, contract (mock backend)
# ---------------------------------------------------------------------------
class _EchoTargetClient(MockEdgeInferenceClient):
    """Returns a fixed answer per prompt so the metric values are known exactly."""

    def __init__(self, answers: dict[str, str]) -> None:
        super().__init__(model_id="test/echo")
        self._answers = answers

    def generate(self, request):  # noqa: D401
        result = super().generate(request)
        return type(result)(task_id=result.task_id, completions=[self._answers[request.task_id]],
                            model_id=result.model_id, is_mock=True)


class TestScoreSample:
    def test_perfect_predictions_score_one(self, web_pools) -> None:
        sample = select_stratified_sample(web_pools, 9, seed=0)
        client = _EchoTargetClient({s.example.example_id: s.example.target for s in sample})
        out = score_sample(client, sample, InProjectConfig())
        assert out["overall"]["edit_similarity"] == 1.0
        assert out["overall"]["exact_match"] == 1.0
        assert out["overall"]["n_examples"] == 9

    def test_empty_predictions_score_zero_exact(self, web_pools) -> None:
        sample = select_stratified_sample(web_pools, 6, seed=0)
        client = _EchoTargetClient({s.example.example_id: "" for s in sample})
        out = score_sample(client, sample, InProjectConfig())
        assert out["overall"]["exact_match"] == 0.0
        assert out["overall"]["edit_similarity"] == 0.0

    def test_only_first_line_is_scored(self, web_pools) -> None:
        sample = select_stratified_sample(web_pools, 3, seed=0)
        client = _EchoTargetClient({s.example.example_id: s.example.target + "\nextra()" for s in sample})
        assert score_sample(client, sample, InProjectConfig())["overall"]["exact_match"] == 1.0

    def test_per_client_aggregates_add_up(self, web_pools) -> None:
        sample = select_stratified_sample(web_pools, 12, seed=0)
        out = score_sample(MockEdgeInferenceClient(), sample, InProjectConfig())
        assert sum(v["n_examples"] for v in out["per_client"].values()) == 12
        assert len(out["rows"]) == 12

    def test_rows_serialize_and_round_trip(self, web_pools, tmp_path) -> None:
        sample = select_stratified_sample(web_pools, 6, seed=0)
        out = score_sample(MockEdgeInferenceClient(), sample, InProjectConfig())
        path = tmp_path / "rows.json"
        path.write_text(json.dumps(out), encoding="utf-8")
        back = json.loads(path.read_text(encoding="utf-8"))
        assert back["overall"] == out["overall"]
        assert {"client", "example_id", "target", "prediction", "edit_similarity",
                "exact_match", "error"} <= set(back["rows"][0])

    def test_result_validates_against_the_eval_result_contract(self, web_pools) -> None:
        sample = select_stratified_sample(web_pools, 6, seed=0)
        agg = score_sample(MockEdgeInferenceClient(), sample, InProjectConfig())["overall"]
        doc = EvalResult(
            adapter=AdapterRef(name="client-flask", version=0, kind=AdapterKind.CLIENT),
            benchmark=BenchmarkName.HUMANEVAL, num_tasks=agg["n_examples"],
            in_project=InProjectMetrics(edit_similarity=agg["edit_similarity"],
                                        exact_match=agg["exact_match"],
                                        n_examples=agg["n_examples"], perplexity=None),
        ).to_dict()
        assert validate_document("eval_result", doc, document_name="test").ok
        assert EvalResult.from_dict(doc).in_project.n_examples == 6


def test_environment_info_has_the_reproducibility_fields() -> None:
    info = environment_info()
    assert {"python", "platform", "packages", "accelerator"} <= set(info)
    assert {"cuda", "mps"} <= set(info["accelerator"])


# ---------------------------------------------------------------------------
# Transformers client: prompt truncation (needs torch; no model download)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
class TestPromptTruncation:
    def _client(self, prompt_tokens):
        import torch

        from evaluation.interfaces.edge_transformers_adapter import TransformersEdgeInferenceClient

        class Tok:
            eos_token_id = 0

            def __call__(self, text, add_special_tokens=True, return_tensors=None):
                ids = [ord(c) for c in text]
                if return_tensors:
                    t = torch.tensor([ids])

                    class Enc(dict):
                        def to(self, _device):
                            return self
                    return Enc(input_ids=t, attention_mask=torch.ones_like(t))
                return {"input_ids": ids}

            def decode(self, ids, skip_special_tokens=True):
                return "".join(chr(int(i)) for i in ids)

        class Model:
            device = "cpu"
            seen = None

            def generate(self, input_ids, attention_mask=None, **kw):
                Model.seen = input_ids
                assert kw["do_sample"] is False and "temperature" not in kw
                return torch.cat([input_ids, torch.tensor([[ord("x")]])], dim=1)

        client = TransformersEdgeInferenceClient.__new__(TransformersEdgeInferenceClient)
        client._model, client._tokenizer = Model(), Tok()
        client._prompt_tokens, client._model_id, client._revision = prompt_tokens, "t", None
        client._adapter_refs = []
        return client, Model

    def _request(self, prompt):
        from evaluation.interfaces.edge_client import GenerationRequest

        return GenerationRequest(task_id="t1", prompt=prompt, max_new_tokens=4, temperature=0.0)

    def test_keeps_only_the_last_n_tokens(self) -> None:
        client, model = self._client(prompt_tokens=5)
        out = client.generate(self._request("abcdefghij"))
        assert "".join(chr(int(i)) for i in model.seen[0]) == "fghij"
        assert out.completions == ["x"]

    def test_none_keeps_the_whole_prompt(self) -> None:
        client, model = self._client(prompt_tokens=None)
        client.generate(self._request("abcdefghij"))
        assert model.seen.shape[1] == 10
