"""Conservative static guidance for checkpoint compatibility."""

import ast
import re
from pathlib import Path


def analyze_patch_impact(descriptor: dict, root: Path, diff: str) -> dict:
    files = descriptor.get("changed_files", [])
    touched = {}
    current = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
        elif line.startswith("+++ "):
            current = None
        elif current and (hunk := re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)):
            start, size = int(hunk[1]), int(hunk[2] or 1)
            touched.setdefault(current, []).append((start, start + max(size, 1) - 1))
    functions = []
    initialization = False
    for filename in files:
        candidate = root / filename
        spans = touched.get(filename, [])
        if candidate.suffix != ".py" or not candidate.is_file() or not spans:
            initialization = True
            continue
        definitions = [node for node in ast.walk(ast.parse(candidate.read_text()))
                       if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for start, end in spans:
            owners = [node for node in definitions if node.lineno <= start <= end <= node.end_lineno]
            if not owners:
                initialization = True
            else:
                functions.append(max(owners, key=lambda node: node.lineno).name)
    initialization |= bool(set(functions) & {"__init__", "run", "_render_template"})
    state_contract = any("/mini_checkpoint/" in file or file.endswith("/checkpoint.py") for file in files)
    return dict(files=files, functions=sorted(set(functions)), target_hook=descriptor["hook"],
                affects_prefix=initialization, state_contract_changed=state_contract,
                earliest_safe_boundary="before_first_query" if initialization else "before_target_step",
                expected_behavior=descriptor["expected_behavior"])


def target_steps(steps: list[dict], descriptor: dict) -> list[dict]:
    if descriptor["hook"] == "timeout_recovery":
        return [step for step in steps if any(call["command"] == descriptor["policy"]["command"]
                                              for call in step["tool_calls"])]
    if descriptor["hook"] == "observation_template":
        return [step for step in steps if any(descriptor["trigger"] in obs["text"] for obs in step["observations"])]
    return []


def check_replay_compatibility(impact: dict, has_checkpoint: bool, requested: str,
                               runtime_compatible: bool, model_calls: int) -> dict:
    if not has_checkpoint or requested == "fresh" or impact["affects_prefix"] and model_calls:
        mode, reason = "fresh", "Patch may change the prefix or requires a fresh run"
    elif requested == "workspace_context" or impact["state_contract_changed"] or not runtime_compatible:
        mode, reason = "workspace_context", "Full Agent state compatibility is unconfirmed"
    else:
        mode, reason = "exact", "Saved decision boundary is eligible for exact replay"
    return dict(compatible=mode == "exact", restore_mode=mode, reason=reason,
                earliest_safe_boundary=impact["earliest_safe_boundary"])
