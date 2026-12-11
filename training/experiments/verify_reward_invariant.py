"""Rescore every strategy that has a reward.json under the NEW BinaryRepairReward
and verify the invariant: official resolved=True ==> reward > 0.

Rebuilds minimal metrics from each recorded reward.json (node_fixed) and the
official SWE-bench report (resolved), then calls the real BinaryRepairReward.score
so the new formula is exercised end-to-end on real per-task outcomes.
"""
import json
from pathlib import Path

from agent_repair_grpo.models import BreakpointSpec, CheckSpec, RepairTask, RolloutResult
from agent_repair_grpo.oracles import CheckRegistryOracle
from agent_repair_grpo.reward import BinaryRepairReward

ROOT = Path("/home/bwren/agent_checkpoint")
SCORER = BinaryRepairReward(CheckRegistryOracle(), 0.1)


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def official_resolved(task_id, version_root):
    p = version_root / "run" / "official-evaluation" / "report.json"
    if not p.exists():
        return None
    return _read_json(p).get(task_id, {}).get("resolved")


def node_fixed_from_artifacts(version_root, reward_json):
    """node_fixed from any recorded scorer output; None if no scorer ran."""
    if reward_json and reward_json.get("node_fixed") is not None:
        return bool(reward_json["node_fixed"])
    for rel in ("run/reward.json", "evaluation.json"):
        doc = _read_json(version_root / rel)
        if not doc:
            continue
        reward_block = doc.get("reward", doc)
        if reward_block.get("node_fixed") is not None:
            return bool(reward_block["node_fixed"])
    return None


def rescore_one(task_id, version, reward_json, version_root):
    resolved = official_resolved(task_id, version_root)
    if resolved is None and reward_json and reward_json.get("official_task_completed") is not None:
        resolved = reward_json["official_task_completed"]
    node_fixed = node_fixed_from_artifacts(version_root, reward_json)
    # If no scorer ever ran, assume node not fixed (conservative: resolved=True
    # still scores 0.5 under the new formula, so the invariant is testable).
    node_fixed_for_score = False if node_fixed is None else node_fixed
    # Rebuild metrics that reproduce the recorded node_fixed and official outcome.
    # forbidden_checks empty -> invert yields passed, so node_fixed = reached ∧ fixed.
    metrics = {"reached": True, "fixed": node_fixed_for_score, "task_completed": resolved}
    checks = lambda key: [CheckSpec("metric_truthy", {"key": key})]
    breakpoint = BreakpointSpec(
        breakpoint_id=f"{task_id}:{version}", checkpoint_path="",
        reach_checks=checks("reached"), success_checks=checks("fixed"),
        forbidden_checks=[],
    )
    task = RepairTask(task_id=task_id, prompt="", source_code_path="",
                      breakpoint=breakpoint, task_checks=checks("task_completed"),
                      max_steps=100)
    rollout = RolloutResult(task_id=task_id, strategy_id=version, steps=0,
                            trajectory=[], final_state={}, metrics=metrics)
    return SCORER.score(task, rollout), resolved, node_fixed


def main():
    rows, violations = [], []
    for task_dir in sorted((ROOT / "tasks").iterdir()):
        if not task_dir.is_dir():
            continue
        repairs = task_dir / "repairs"
        if not repairs.exists():
            continue
        for v in sorted(repairs.glob("strategy-*")):
            version_root = v
            resolved = official_resolved(task_dir.name, v)
            if resolved is None:
                continue  # no official verifier result -> not an evaluated sample
            reward_json = _read_json(v / "reward.json")
            result, resolved, node_fixed = rescore_one(task_dir.name, v.name, reward_json, version_root)
            row = {
                "task_id": task_dir.name, "strategy": v.name,
                "resolved": resolved, "node_fixed": node_fixed,
                "old_reward": reward_json.get("reward") if reward_json else None,
                "new_reward": result.reward,
                "new_task_completed": result.task_completed,
                "node_disagreement": result.details.get("node_disagreement", False),
            }
            rows.append(row)
            if resolved is True and not (result.reward is not None and result.reward > 0):
                violations.append(row)
    out = ROOT / "verify_reward_invariant.json"
    out.write_text(json.dumps(
        {"rows": rows, "violations": violations,
         "invariant_holds": not violations, "row_count": len(rows)},
        indent=2, ensure_ascii=False))
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\nrows={len(rows)} violations={len(violations)} invariant_holds={not violations}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
