import json
import subprocess
import difflib
from pathlib import Path

from agent_repair_grpo.experiment_tree import TaskArtifactTree

root = Path.home() / "agent_checkpoint"
instance = "astropy__astropy-12907"
row = next(json.loads(line) for line in (root / "data/lite-10.jsonl").read_text().splitlines()
           if json.loads(line)["instance_id"] == instance)
tree = TaskArtifactTree(root, instance, root / "agent-checkpoint-core-main")
tree.initialize(row)
items = [
    ("verification_gate", "Expose a safe decision-boundary verification gate."),
    ("evidence_driven_recovery", "Expose a concrete tool-evidence check for recovery."),
    ("submission_integrity", "Expose a conservative submission-integrity check."),
]
methods = [
    "    def repair_verification_gate(self) -> bool:\n        return bool(self._at_decision_boundary)\n",
    "    def repair_has_evidence(self) -> bool:\n        return any(m.get('role') == 'tool' and m.get('content') for m in self.messages)\n",
    "    def repair_submission_integrity(self) -> bool:\n        return bool(self.messages) and self.messages[-1].get('role') == 'exit'\n",
]
for i, ((name, focus), method) in enumerate(zip(items, methods), 1):
    version = f"repair-{i:03}"
    if (root / "tasks" / instance / "repairs" / version).exists():
        continue
    target = tree.create_repair(version, "baseline", {"name": name, "focus": focus,
        "generation_status": "fallback_template", "source_step_id": "unknown"})
    src = target / "agent-framework/src/minisweagent/agents/default.py"
    text = src.read_text()
    needle = "    def query(self) -> dict:\n"
    assert needle in text
    new_text = text.replace(needle, method + "\n" + needle, 1)
    src.write_text(new_text)
    diff = difflib.unified_diff(text.splitlines(True), new_text.splitlines(True),
        fromfile="a/src/minisweagent/agents/default.py",
        tofile="b/src/minisweagent/agents/default.py")
    (target / "proposal.diff").write_text("".join(diff))
    tree.verify_checkpoint_framework(version)
    (target / "strategy.json").write_text(json.dumps({"name": name, "focus": focus,
        "generation_status": "fallback_template", "source": "manual-auditable-fallback"}, indent=2))
print("created", len(items))
