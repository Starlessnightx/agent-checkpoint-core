from difflib import unified_diff
from pathlib import Path

import pytest

from minisweagent.evolver.source_patch import stage
from minisweagent.evolver.workflow import describe, effect, reflect


def patch_text(path: str, old: str, new: str) -> str:
    return f"diff --git a/{path} b/{path}\n" + "".join(
        unified_diff(old.splitlines(True), new.splitlines(True), f"a/{path}", f"b/{path}")
    )


def test_source_patch_stages_separately_and_cannot_patch_verifier(tmp_path: Path) -> None:
    base = tmp_path / "base"
    path = "src/minisweagent/worker.py"
    file = base / path
    file.parent.mkdir(parents=True)
    file.write_text("result = 1\n")
    candidate = stage(patch_text(path, "result = 1\n", "result = 2\n"), tmp_path / "candidate", [], base)
    assert (candidate.root / path).read_text() == "result = 2\n"
    assert file.read_text() == "result = 1\n"
    assert candidate.files == [path]
    candidate.verify_tree()
    (candidate.root / path).write_text("result = 3\n")
    with pytest.raises(ValueError, match="modified"):
        candidate.verify_tree()
    with pytest.raises(ValueError, match="inside src/minisweagent"):
        stage(patch_text("tests/test.sh", "exit 1\n", "exit 0\n"), tmp_path / "invalid", [], base)


def test_source_evidence_checks_new_messages_and_keeps_independent_reward() -> None:
    proposal = dict(hook="source_patch", mechanism="interaction", signal="command_error",
                    expected_behavior="marker emitted", diff="patch",
                    evidence={"role": "assistant", "contains": "marker"})
    patch = describe(proposal) | {"patch_sha256": "sha"}
    report = dict(status="completed", score={"rewards": {"reward": 1}, "error_type": None},
                  evaluation_id="id", verifier_digest="digest", new_model_calls=1, resume_mode="exact",
                  runtime_revision={"source_patch_sha256": "sha"})
    history = [{"role": "assistant", "content": "old marker"}, {"role": "assistant", "content": "new response"}]
    evidence = effect(report, {"messages": history}, patch, inherited_calls=1)
    assert evidence["activation_kind"] == "candidate_runtime_loaded"
    assert evidence["source_evidence"] == "missing"
    assert reflect(evidence, patch, False)["decision"] == "REVISE"
    history[-1]["content"] = "new marker"
    evidence = effect(report, {"messages": history}, patch, inherited_calls=1)
    assert evidence["source_message_indices"] == [1]
    assert reflect(evidence, patch, False)["decision"] == "KEEP"
