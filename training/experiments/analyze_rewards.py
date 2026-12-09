"""Reward analysis over all strategies: per task×strategy table, grouped by
optimization focus, and BEFORE (baseline snapshot) vs AFTER (current) comparison.

Reads reward.json + official report + strategy.json for every strategy, then
writes reward_analysis.json and prints a readable report.
"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/bwren/agent_checkpoint")
BASELINE = ROOT / "baselines/baseline-20261205-reward-redesign/score_all_results.json"


def _load(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def collect():
    rows = []
    for d in sorted((ROOT / "tasks").glob("*/repairs/strategy-*")):
        strat = _load(d / "strategy.json")
        if not strat:
            continue
        task = d.parent.parent.name
        rj = _load(d / "reward.json") or {}
        rep = _load(d / "run/official-evaluation/report.json") or {}
        resolved = rep.get(task, {}).get("resolved") if rep else None
        summary = _load(d / "run/run-summary.json") or {}
        rows.append({
            "task_id": task,
            "strategy": d.name,
            "focus": strat.get("name"),
            "source_step_id": strat.get("source_step_id"),
            "reward": rj.get("reward"),
            "node_fixed": rj.get("node_fixed"),
            "task_completed": rj.get("task_completed"),
            "resolved": resolved,
            "eligible": rj.get("eligible"),
            "node_disagreement": rj.get("details", {}).get("node_disagreement"),
            "run_status": summary.get("status"),
            "steps": summary.get("continuation_calls"),
        })
    return rows


def main():
    rows = collect()
    by_focus = defaultdict(list)
    by_task = defaultdict(list)
    for r in rows:
        by_focus[r["focus"]].append(r)
        by_task[r["task_id"]].append(r)

    baseline = _load(BASELINE) or []
    base_by = {(b["task_id"], b["strategy"]): b for b in baseline}

    report = {"rows": rows, "by_focus": {}, "by_task": {}}
    print("=" * 90)
    print("PER-STRATEGY REWARDS")
    print(f"{'task':<32}{'strategy':<12}{'focus':<24}{'reward':<9}{'resolved':<9}{'node':<7}{'steps'}")
    for r in rows:
        print(f"{r['task_id']:<32}{r['strategy']:<12}{str(r['focus']):<24}"
              f"{str(r['reward']):<9}{str(r['resolved']):<9}{str(r['node_fixed']):<7}{r['steps']}")

    print("\n" + "=" * 90)
    print("GROUPED BY OPTIMIZATION FOCUS")
    for focus, items in sorted(by_focus.items(), key=lambda x: str(x[0])):
        elig = [i for i in items if i["reward"] is not None]
        resolved_n = sum(1 for i in items if i["resolved"] is True)
        rewards = [i["reward"] for i in elig]
        avg = sum(rewards) / len(rewards) if rewards else None
        print(f"\n[{focus}]  n={len(items)}  evaluated={len(elig)}  resolved={resolved_n}  "
              f"avg_reward={avg if avg is None else round(avg,4)}")
        for i in items:
            print(f"    {i['task_id']:<30}{i['strategy']:<12} reward={str(i['reward']):<8}"
                  f" resolved={i['resolved']} node={i['node_fixed']} disagree={i['node_disagreement']}")
        report["by_focus"][str(focus)] = {
            "n": len(items), "evaluated": len(elig), "resolved": resolved_n,
            "avg_reward": avg, "rewards": rewards,
        }

    print("\n" + "=" * 90)
    print("BY TASK (best strategy per task)")
    for task, items in sorted(by_task.items()):
        elig = [i for i in items if i["reward"] is not None]
        best = max(elig, key=lambda i: i["reward"]) if elig else None
        print(f"\n{task}  strategies={len(items)}")
        for i in items:
            mark = " <== BEST" if best and i is best else ""
            print(f"    {i['strategy']:<12}{str(i['focus']):<24}reward={str(i['reward']):<8}"
                  f"resolved={i['resolved']}{mark}")
        report["by_task"][task] = {
            "n": len(items),
            "best": {"strategy": best["strategy"], "focus": best["focus"], "reward": best["reward"]}
            if best else None,
            "resolved_any": any(i["resolved"] is True for i in items),
        }

    print("\n" + "=" * 90)
    print("BEFORE (baseline snapshot) vs AFTER for strategies present in both")
    changed = []
    for r in rows:
        b = base_by.get((r["task_id"], r["strategy"]))
        if b and b.get("new_reward") is not None and r["reward"] is not None:
            delta = r["reward"] - b["new_reward"]
            if abs(delta) > 1e-9:
                changed.append({"task_id": r["task_id"], "strategy": r["strategy"],
                                "before": b["new_reward"], "after": r["reward"], "delta": delta})
    if changed:
        for c in changed:
            print(f"    {c['task_id']:<30}{c['strategy']:<12}"
                  f"{round(c['before'],4):<10}-> {round(c['after'],4):<10}delta={round(c['delta'],4):+}")
    else:
        print("    no strategy changed reward vs baseline")
    report["baseline_deltas"] = changed

    out = ROOT / "reward_analysis.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
