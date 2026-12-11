import json

import pytest

from agent_repair_grpo.experiment_tree import TaskArtifactTree


def framework(tmp_path):
    root = tmp_path / "framework"
    (root / "src/minisweagent/mini_checkpoint").mkdir(parents=True)
    (root / "src/minisweagent/mini_checkpoint/store.py").write_text("checkpoint")
    (root / "src/minisweagent/checkpoint.py").write_text("entry")
    (root / "src/minisweagent/agents").mkdir()
    (root / "src/minisweagent/agents/default.py").write_text("agent")
    return root


def test_versions_are_separate_and_checkpoint_framework_is_protected(tmp_path):
    source = framework(tmp_path)
    tree = TaskArtifactTree(tmp_path / "out", "task-1", source)
    tree.initialize({"instance_id": "task-1"})
    first = tree.create_repair("repair-001", "baseline", {"text": "change agent"})
    (first / "agent-framework/src/minisweagent/agents/default.py").write_text("repaired")
    tree.record_result("repair-001", {"reward": 0.9})
    assert "repair-001 [evaluated] reward=0.9" in tree.render()
    assert json.loads((first / "strategy.json").read_text())["text"] == "change agent"
    second = tree.create_repair("repair-002", "repair-001", {"text": "revise"})
    assert (second / "agent-framework/src/minisweagent/agents/default.py").read_text() == "repaired"
    (second / "agent-framework/src/minisweagent/checkpoint.py").write_text("broken")
    with pytest.raises(ValueError, match="protected checkpoint"):
        tree.record_result("repair-002", {"reward": 1.0})
