"""Batch-run evaluate_repair_reward.py over every strategy dir that has an
official SWE-bench report, then print a compact table and write a summary.
source_step comes from each strategy.json; broad_test_marker auto-derives.
"""
import json
import subprocess
from pathlib import Path

ROOT = Path("/home/bwren/agent_checkpoint")
TRAINING = ROOT / "training"
PY = str(ROOT / ".venv/bin/python")
SCORER = str(TRAINING / "experiments/evaluate_repair_reward.py")
FRAMEWORK = str(ROOT / "agent-checkpoint-core-main")


def main():
    rows = []
    for d in sorted((ROOT / "tasks").glob("*/repairs/strategy-*")):
        rep = d / "run/official-evaluation/report.json"
        summary = d / "run/run-summary.json"
        # Score any strategy that actually ran (has a run-summary). Strategies
        # whose own agent code crashed have no official report but must still be
        # scored (as reward 0), not silently skipped.
        if not rep.exists() and not summary.exists():
            continue
        inst = d.parent.parent.name
        ver = d.name
        try:
            step = int(json.loads((d / "strategy.json").read_text()).get("source_step_id", 1))
        except Exception:
            step = 1
        proc = subprocess.run(
            [PY, SCORER, "--root", str(ROOT), "--instance", inst, "--version", ver,
             "--source-step", str(step), "--framework-source", FRAMEWORK],
            cwd=str(TRAINING), env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin"},
            capture_output=True, text=True,
        )
        try:
            result = json.loads(proc.stdout)
        except Exception:
            rows.append({"task_id": inst, "strategy": ver, "error": proc.stderr[-300:]})
            continue
        rows.append({
            "task_id": inst, "strategy": ver,
            "reward": result.get("reward"),
            "node_fixed": result.get("node_fixed"),
            "resolved": result.get("official_task_completed"),
            "eligible": result.get("eligible"),
            "node_disagreement": result.get("details", {}).get("node_disagreement"),
        })
    rows.sort(key=lambda r: (r.get("task_id", ""), r.get("strategy", "")))
    print(f"{'task':<32} {'strategy':<12} {'reward':<8} {'node':<6} {'resolved':<8} {'disagree'}")
    for r in rows:
        if "error" in r:
            print(f"{r['task_id']:<32} {r['strategy']:<12} ERROR {r['error'][:60]}")
            continue
        print(f"{r['task_id']:<32} {r['strategy']:<12} {str(r['reward']):<8} "
              f"{str(r['node_fixed']):<6} {str(r['resolved']):<8} {r['node_disagreement']}")
    resolved_true = [r for r in rows if r.get("resolved") is True]
    violations = [r for r in resolved_true if not (r.get("reward") is not None and r["reward"] > 0)]
    print(f"\nresolved=True: {len(resolved_true)} | reward>0: "
          f"{sum(1 for r in resolved_true if r.get('reward') is not None and r['reward']>0)} | "
          f"violations: {len(violations)}")
    out = ROOT / "score_all_results.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
