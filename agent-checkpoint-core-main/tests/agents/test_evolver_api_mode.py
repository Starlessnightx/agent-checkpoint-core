"""Exercise the HTTP protocol and training freeze without GPU dependencies."""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from typer.testing import CliRunner

from minisweagent.evolver import cloud, training_round
from minisweagent.evolver.analysis import read, save
from minisweagent.evolver.candidate_repair import validate
from minisweagent.evolver.cli import app
from minisweagent.evolver.harness_dag import HarnessDAG
from minisweagent.evolver.prompts import PROPOSE_A, PROPOSE_B, REFLECT
from minisweagent.evolver.schemas import CheckpointGroup, ProposalJob, Reflection, SearchState
from minisweagent.evolver.search_controller import SearchController
from minisweagent.evolver.search_model import SearchModel
from minisweagent.evolver.training_guard import TrainingDisabled, require_training
from minisweagent.evolver.workflow import model_endpoint


@pytest.mark.parametrize(("flag",), [(None,), ("0",)])
def test_training_entry_points_are_guarded_before_side_effects(tmp_path: Path, monkeypatch, flag) -> None:
    if flag is None:
        monkeypatch.delenv("MINI_EVOLVER_ENABLE_TRAINING", raising=False)
    else:
        monkeypatch.setenv("MINI_EVOLVER_ENABLE_TRAINING", flag)
    data, output = tmp_path / "missing", tmp_path / "output"
    for name, args, function, values in [
        ("train", [data, output, "revision"], cloud.train, [data, output, "model", "revision", 8, 1, 1]),
        ("train-round", [data, output, "revision"], training_round.start, [data, output, "model", "revision", "sft"]),
        ("package", [data, output], cloud.package, [data, output]),
        ("promote", [data, data, data, output], cloud.promote, [data, data, data, output]),
        ("publish-round", [data, data, data, output], training_round.publish, [data, data, data, output]),
    ]:
        result = CliRunner().invoke(app, ["cloud", name, *map(str, args)])
        assert result.exit_code != 0 and "MINI_EVOLVER_ENABLE_TRAINING=1" in result.output
        with pytest.raises(TrainingDisabled):
            function(*values)
        assert not list(tmp_path.iterdir())
    assert {"torch", "transformers", "trl", "peft"}.isdisjoint(sys.modules)
    monkeypatch.setenv("MINI_EVOLVER_ENABLE_TRAINING", "1")
    require_training()


def test_explicit_endpoint_precedes_release(tmp_path: Path, monkeypatch) -> None:
    release = tmp_path / "release.json"
    previous = {"model": "local", "base_url": "http://localhost:9000/v1", "revision": "local-revision"}
    save(release, {"endpoint": previous})
    monkeypatch.setenv("MINI_EVOLVER_RELEASE", str(release))
    for name in ("MINI_EVOLVER_MODEL", "MINI_EVOLVER_BASE_URL", "MINI_EVOLVER_MODEL_REVISION"):
        monkeypatch.delenv(name, raising=False)
    assert model_endpoint() == previous
    monkeypatch.setenv("MINI_EVOLVER_MODEL", "qwen-max")
    with pytest.raises(ValueError, match="Set both"):
        model_endpoint()
    monkeypatch.setenv("MINI_EVOLVER_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1/")
    assert model_endpoint(allow_release=False) == {"model": "qwen-max",
                                                   "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"}


def test_api_roles_retry_and_audit_without_training(tmp_path: Path, monkeypatch) -> None:
    key = "fixture-secret-credential"
    monkeypatch.setenv("MINI_EVOLVER_API_KEY", key)
    monkeypatch.setenv("MINI_EVOLVER_ENABLE_TRAINING", "0")
    received = []
    patch = dict(hook="observation_template", hypothesis="Fix recovery", mechanism="tool recovery",
                 signal="command_error", trigger="failed", reminder="Retry once", expected_behavior="Restore progress",
                 regression_risks=[])
    reflect = {"decision": "KEEP", "reason": "Verified", "evidence_refs": ["case:step"]}
    responses = {
        "proposer_a": [429, 503, patch],
        "reflector": ["malformed", reflect],
        "proposer_b": [patch | {"reminder": "Retry only once"}],
        "invalid": ["bad", ["not an object"], {key: "echo"}],
        "timeout": ["timeout"],
        "invalid_search": ["bad", "bad", "bad"],
    }

    class Server(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/v1/chat/completions"
            assert self.headers["Authorization"] == f"Bearer {key}"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert request["model"] == "qwen-max" and request["temperature"] == 0
            assert request["response_format"] == {"type": "json_object"}
            assert "JSON" in request["messages"][0]["content"]
            operation = json.loads(request["messages"][1]["content"]).get("operation", "invalid_search")
            received.append(operation)
            response = responses[operation].pop(0)
            if response == "timeout":
                time.sleep(0.3)
                self.close_connection = True
                return
            if isinstance(response, int):
                self.send_error(response)
                return
            body = response if isinstance(response, str) else json.dumps(response)
            raw = json.dumps({"model": "qwen-fixture-snapshot", "system_fingerprint": "fp-fixture",
                              "choices": [{"message": {"content": body}}], "usage": {"total_tokens": 5}}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(raw)

    def reflect_schema(value: dict) -> dict:
        decision = Reflection.model_validate(value)
        decision.check_evidence({"case:step"})
        return decision.model_dump(mode="json")

    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = {"model": "qwen-max", "base_url": f"http://127.0.0.1:{server.server_port}/v1", "revision": "fixture"}
            model = SearchModel(tmp_path / "audit", endpoint, retries=2, maximum=12, timeout=0.15)
            call = model.scope("roles")
            for role, prompt, schema in (("proposer_a", PROPOSE_A, validate), ("reflector", REFLECT, reflect_schema),
                                         ("proposer_b", PROPOSE_B, validate)):
                assert call(role, role, prompt, {"operation": role}, schema)
            with pytest.raises(ValueError, match="invalid structured output"):
                call("invalid", "proposer_a", PROPOSE_A, {"operation": "invalid"}, validate)
            timeout = SearchModel(tmp_path / "timeout", endpoint, retries=0, maximum=2, timeout=0.1)
            with pytest.raises(ValueError, match="MODEL_TRANSPORT_ERROR"):
                timeout.scope("timeout")("timeout", "proposer_a", PROPOSE_A, {"operation": "timeout"}, validate)
            assert model.usage() == (9, 35)
            before = len(received)
            assert model.scope("roles")("proposer_b", "proposer_b", PROPOSE_B, {"operation": "proposer_b"}, validate)
            with pytest.raises(ValueError, match="JSON_SCHEMA_ERROR"):
                call("invalid", "proposer_a", PROPOSE_A, {"operation": "invalid"}, validate)
            assert len(received) == before

            package = tmp_path / "src/minisweagent"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("")
            controller = SearchController.__new__(SearchController)
            controller.output = tmp_path / "search"
            controller.dag = HarnessDAG(controller.output)
            root = controller.dag.add(tmp_path, {})
            controller.spec = {}
            controller.state = SearchState(best_harness_id=root.version_id)
            controller.model = SearchModel(controller.output / "role-interactions", endpoint, retries=0, maximum=3)
            job = ProposalJob(job_id="invalid-search", source_harness_id=root.version_id, discovery_mode="anchor_first",
                              hypothesis="Fix recovery", target_component="tool", expected_effect="Restore progress",
                              objective_metrics=["reward"], evaluation_plan="checkpoint_group")
            group = CheckpointGroup(group_id="group", source_epoch_id=0, discovery_mode="anchor_first",
                                    mechanism_summary="Recovery", anchor_ids=[], cases=[], coverage={}, provenance={})
            with pytest.raises(ValueError, match="invalid structured output"):
                controller.chain(job, group)
            assert set(controller.dag.versions) == {root.version_id}
            assert controller.state.evolution_round == 0 and controller.state.pending_full_ids == []
            assert not (controller.output / "completed-rounds").exists()
        finally:
            server.shutdown()
            thread.join()
    records = {read(path)["operation"]: read(path) for path in (tmp_path / "audit").glob("*.json")}
    assert [item["http_status"] for item in records["proposer_a"]["audit"][:2]] == [429, 503]
    assert records["proposer_b"]["audit"][0]["reported_model"] == "qwen-fixture-snapshot"
    assert "result" not in records["invalid"] and key not in json.dumps(records)
    assert {"torch", "transformers", "trl", "peft"}.isdisjoint(sys.modules)


def test_failed_transport_receipt_keeps_error_type_for_recovery(tmp_path: Path) -> None:
    from minisweagent.evolver.harness_dag import identity
    from minisweagent.evolver.workflow import ModelTransportError

    endpoint = {"base_url": "http://localhost:1/v1", "model": "fixture"}
    model = SearchModel(tmp_path, endpoint, retries=0, maximum=1)
    call = model.scope("round")
    operation, role = "proposal_with_source", "proposer_a"
    key = identity(["round", operation, role, PROPOSE_A, {}, endpoint])
    save(tmp_path / f"{key}.json", {"audit": [], "failure": "MODEL_TRANSPORT_ERROR: TimeoutError"})
    with pytest.raises(ModelTransportError, match="TimeoutError"):
        call(operation, role, PROPOSE_A, {}, validate)
