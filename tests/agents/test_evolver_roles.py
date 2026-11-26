import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from minisweagent.evolver.context_builder import reflector
from minisweagent.evolver.prompts import PROPOSE_A, PROPOSE_B, REFLECT
from minisweagent.evolver.trajectory import event_windows
from minisweagent.evolver.workflow import ask_evolver, reflect


def test_model_authority_and_format_repair() -> None:
    calls = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(request)
            index = len(calls)
            payload = {
                1: {"hypothesis": "audited proposal"},
                2: {"decision": "KEEP", "reason": "Retest repaired", "evidence_refs": ["fabricated"]},
                3: {"decision": "KEEP", "reason": "Retest repaired", "evidence_refs": ["h1:event-2"]},
                4: {"decision": "REVISE", "reason": "Control failed", "revision_instruction": "Limit the hook to errors.",
                    "evidence_refs": ["control:1:verifier"]},
            }[index]
            raw = json.dumps({"model": "test", "choices": [{"message": {"content": json.dumps(payload)}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        endpoint = {"model": "test", "base_url": f"http://127.0.0.1:{server.server_port}/v1"}
        audit = []
        try:
            ask_evolver(PROPOSE_A, {}, endpoint=endpoint, role="proposer_a", audit=audit, validate=lambda value: value)
            profile = {"validity": "completed", "rewards": {"reward": 0}, "activation": "observed",
                       "mechanism": "target_retest_passed"}
            context = reflector({}, diff="", sources={}, pair=None, effect=profile,
                                evidence={"evidence_index": {"h1:event-2": {"returncodes": [0]}}},
                                history=[], mode="paired_structured")
            assert reflect(profile, {}, True, endpoint=endpoint, evidence=context, audit=audit)["decision"] == "KEEP"
            profile = profile | {"rewards": {"reward": 1}, "regression": "detected", "related_cases": [
                {"task": "normal", "kind": "normal", "effect": {"rewards": {"reward": 0}, "regression": "detected"}}
            ]}
            context = reflector({}, diff="", sources={}, pair=None, effect=profile, evidence={}, history=[], mode="paired_structured")
            assert reflect(profile, {}, True, endpoint=endpoint, evidence=context, audit=audit)["decision"] == "REVISE"
            try:
                reflect(profile | {"paired_validity": "INVALID"}, {}, True, endpoint=endpoint, audit=audit)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid evaluation reached the Reflector")
        finally:
            server.shutdown()
            thread.join()
    assert [call["model"] for call in calls] == ["test"] * 4
    assert audit[1]["parsed_response"] is None and audit[1]["format_error"]
    assert audit[2]["parsed_response"]["decision"] == "KEEP"
    assert PROPOSE_A != PROPOSE_B != REFLECT


def test_evidence_windows_include_early_failure_and_are_stable() -> None:
    events = [{"step": i} for i in range(100)]
    expected = [{"step": i} for i in (1, 2, 3, 96, 97, 98)]
    assert event_windows(events, [2, 97]) == expected
    assert event_windows(events, [2, 97]) == expected


def test_keep_and_version_acceptance_are_independent() -> None:
    from minisweagent.evolver.workflow import accepted_version

    keep = {"decision": "KEEP"}
    full = {"status": "completed", "score": {"rewards": {"reward": 0}}}
    assert not accepted_version(keep, full)
    full["score"]["rewards"]["reward"] = 1
    assert not accepted_version(keep, full, "HOLD")
    assert accepted_version(keep, full, "ACCEPT")
    assert keep["decision"] == "KEEP"


def test_type_b_uses_parent_source_and_keeps_cited_context(tmp_path) -> None:
    from difflib import unified_diff
    from minisweagent.evolver.context_builder import proposer_b
    from minisweagent.evolver.schemas import Reflection, RevisionRequest
    from minisweagent.evolver.source_patch import stage

    name = "src/minisweagent/policy.py"
    base = tmp_path / "h0"
    (base / name).parent.mkdir(parents=True)
    (base / name).write_text("first = 0\nsecond = 0\n")

    def patch(old: str, new: str) -> str:
        return f"diff --git a/{name} b/{name}\n" + "".join(
            unified_diff(old.splitlines(True), new.splitlines(True), f"a/{name}", f"b/{name}")
        )

    h1 = stage(patch("first = 0\nsecond = 0\n", "first = 1\nsecond = 0\n"), tmp_path / "h1", [], base)
    h2 = stage(patch("first = 1\nsecond = 0\n", "first = 1\nsecond = 2\n"), tmp_path / "h2", [], h1.root)
    assert (h2.root / name).read_text() == "first = 1\nsecond = 2\n"
    cited = "h1:event-99"
    evidence = {"evidence_index": {f"h1:event-{i}": {"step": i} for i in range(100)}}
    request = RevisionRequest(source_parent_id="h1", evaluation_baseline_id="h1",
                              current_candidate={"configuration": {"hint": "existing"}},
                              reflection=Reflection(decision="REVISE", reason="Retest", evidence_refs=[cited],
                                                    revision_instruction="Preserve first; change second."),
                              evidence=evidence)
    context = proposer_b(request, {"files": [name]})
    assert context["source_parent_id"] == context["evaluation_baseline_id"] == "h1"
    assert context["current_candidate"]["configuration"]["hint"] == "existing"
    assert context["reflection"]["revision_instruction"] == "Preserve first; change second."
    assert context["evidence"]["evidence_index"][cited]["step"] == 99
