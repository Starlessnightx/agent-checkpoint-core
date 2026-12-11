"""Single-source rebuild of the reward summary files from on-disk reward.json +
official SWE-bench reports. Replaces the three mutually-contradictory stale
summaries (reward_summary.json / strict_reward_diagnostic.json / CURRENT_RESULTS)
with one consistent view.

Run: cd training && PYTHONPATH=. python experiments/regenerate_summaries.py
"""
import json
from pathlib import Path

ROOT = Path("/home/bwren/agent_checkpoint")


def _load(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def official_resolved(task_id, version_root):
    doc = _load(version_root / "run" / "official-evaluation" / "report.json")
    if not doc:
        return None
    return doc.get(task_id, {}).get("resolved")


def status_of(reward, resolved, node_fixed):
    if reward is None:
        return "not_evaluated_excluded"
    if resolved is True:
        return "resolved"
    if reward and reward > 0:
        return "node_fixed_task_unresolved"
    return "failed"


def main():
    samples, rows = [], []
    counts = {"total": 0, "evaluated": 0, "resolved": 0, "not_evaluated": 0,
              "failed": 0, "node_disagreement": 0}
    for task_dir in sorted((ROOT / "tasks").iterdir()):
        if not task_dir.is_dir():
            continue
        repairs = task_dir / "repairs"
        if not repairs.exists():
            continue
        for v in sorted(repairs.glob("strategy-*")):
            rj = _load(v / "reward.json")
            resolved = official_resolved(task_dir.name, v)
            if rj is None:
                # No reward scored yet; record as not_evaluated if no official report either.
                if resolved is None:
                    continue
                reward, node_fixed, task_completed, step_cost = None, None, None, None
                basis = "no_reward_scored"
            else:
                reward = rj.get("reward")
                node_fixed = rj.get("node_fixed")
                task_completed = rj.get("task_completed")
                step_cost = rj.get("step_cost")
                basis = rj.get("evaluation_status", "evaluated")
            status = status_of(reward, resolved, node_fixed)
            disagree = bool(rj and rj.get("details", {}).get("node_disagreement"))
            samples.append({
                "task_id": task_dir.name, "strategy_id": v.name,
                "reward": reward, "eligible": reward is not None,
                "resolved": resolved, "node_fixed": node_fixed,
                "task_completed": task_completed, "status": status,
                "node_disagreement": disagree,
            })
            rows.append({
                "task_id": task_dir.name, "strategy_id": v.name,
                "reward": reward, "node_fixed": node_fixed,
                "task_completed": task_completed, "step_cost": step_cost,
                "resolved": resolved, "evaluation_basis": basis, "status": status,
            })
            counts["total"] += 1
            if reward is None:
                counts["not_evaluated"] += 1
            else:
                counts["evaluated"] += 1
            if resolved is True:
                counts["resolved"] += 1
            if status == "failed":
                counts["failed"] += 1
            if disagree:
                counts["node_disagreement"] += 1

    summary = {
        "samples": samples,
        "counts": counts,
        "formula": "0 if node not fixed and task not resolved; 0.5-step_cost if exactly one of {node fixed, task resolved}; 1-step_cost if both; None if not evaluated (excluded from GRPO advantages)",
        "note": "ground-truth resolved is primary; node Oracle only adds 0.5/1.0 granularity and never zeroes a resolved task",
    }
    diagnostic = {
        "formula": summary["formula"],
        "rows": rows,
        "counts": counts,
    }
    (ROOT / "reward_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (ROOT / "strict_reward_diagnostic.json").write_text(json.dumps(diagnostic, ensure_ascii=False, indent=2))
    print(json.dumps(counts, indent=2))
    print(f"resolved rows: {[(r['task_id'], r['strategy_id'], r['reward']) for r in rows if r['resolved'] is True]}")
    print(f"wrote {ROOT/'reward_summary.json'} and {ROOT/'strict_reward_diagnostic.json'}")


if __name__ == "__main__":
    main()
