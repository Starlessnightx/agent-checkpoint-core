"""Analyze held-out full-run references without revealing them to selectors."""
import json
import random
import time
from pathlib import Path
from statistics import mean

from forkevo_real_baselines import OUT
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import atomic_json


def outcome(row, source=None):
    verifier_reward = (row.get("score", {}).get("rewards") or {}).get("reward")
    root = row.get("output")
    if not root or row.get("task_definition_unchanged") is not True:
        return None
    folder = Path(root) / "agent"
    path = folder / "trajectory.json"
    count = row.get("new_model_calls")
    end_status = None
    worker_path = folder / "checkpoint-result.json"
    if worker_path.is_file():
        worker = json.loads(worker_path.read_text())
        end_status = worker.get("outcome", {}).get("exit_status")
        if not path.is_file() and worker.get("trajectory"):
            path = Path(worker["trajectory"])
    reward = verifier_reward
    if reward is None and end_status in {"LimitsExceeded", "TimeExceeded", "RepeatedFormatError"}:
        reward = 0
    if reward is None or not path.is_file() or not isinstance(count, int):
        return None
    messages = json.loads(path.read_text())["messages"]
    calls = [m for m in messages if m["role"] == "assistant"]
    suffix = calls[len(calls)-count:]
    usages = [m.get("extra", {}).get("response", {}).get("usage", {}).get("total_tokens")
              for m in suffix]
    if len(suffix) != count or any(not isinstance(n, int) for n in usages):
        return None
    return dict(reward=reward, verifier_reward=verifier_reward, exit_status=end_status,
                tokens=sum(usages), source=source, trial=root)


def main():
    raw = json.loads((OUT/"matrix-status.json").read_text())
    rows = {tuple(key.split("/")): outcome(row, key.split("/")[2]) for key,row in raw.items()}
    repo = Repository(OUT/"store")
    prefix = {}
    for source in {key[2] for key in rows if key[2] != "full"}:
        messages = repo.load_agent(source)["messages"]
        usages = [m.get("extra", {}).get("response", {}).get("usage", {}).get("total_tokens")
                  for m in messages if m["role"] == "assistant"]
        prefix[source] = sum(usages) if all(isinstance(n,int) for n in usages) else None
    comparisons = []
    for task in sorted({key[0] for key in rows}):
        for candidate in ("error-only","always"):
            versions = ("baseline",candidate)
            references = {p: [rows.get((task,p,"full",str(i))) for i in (2,3)] for p in versions}
            if any(x is None for samples in references.values() for x in samples):
                continue
            ref = {p:mean(x["reward"] for x in samples) for p,samples in references.items()}
            points = list(dict.fromkeys(key[2] for key in rows if key[0]==task and key[2]!="full"))
            for budget in (100_000, 300_000, 1_000_000, 3_000_000, 10_000_000):
                for method in ("full","random","early","late","random-first-use","early-first-use","late-first-use"):
                    eligible = ["full"] if method=="full" else points.copy()
                    if method.startswith("random"):
                        random.Random(71).shuffle(eligible)
                    if method.startswith("late"):
                        eligible.reverse()
                    spent, observations = 0, []
                    for point in eligible:
                        paid_prefix = False
                        for repeat in range(2):
                            pair = [rows.get((task,p,point,str(repeat))) for p in versions]
                            if any(x is None for x in pair):
                                continue
                            charge = sum(x["tokens"] for x in pair)
                            if method.endswith("-first-use") and not paid_prefix:
                                if prefix[point] is None:
                                    break
                                charge += prefix[point]
                            if spent + charge > budget:
                                break
                            spent += charge
                            paid_prefix = True
                            observations.append(dict(point=point, delta=pair[1]["reward"]-pair[0]["reward"]))
                    delta = sum(x["delta"] for x in observations)
                    selected = candidate if delta>0 else "baseline"
                    comparisons.append(dict(task=task, candidate=candidate, budget=budget, method=method,
                                            tokens=spent, observations=observations, reference=ref,
                                            decision="KEEP" if delta>0 else "REVERT" if delta<0 else "UNCERTAIN",
                                            regret=max(ref.values())-ref[selected]))
    paired_effects = []
    for (task, policy, point, rep), candidate in rows.items():
        if policy == "baseline" or point == "full":
            continue
        control = rows.get((task, "baseline", point, rep))
        label = "unmeasurable"
        if candidate is not None and control is not None:
            difference = candidate["reward"] - control["reward"]
            label = "rescue" if difference > 0 else "harm" if difference < 0 else "tie"
        paired_effects.append(dict(task=task, policy=policy, checkpoint=point,
                                   repetition=int(rep), label=label, control=control,
                                   candidate=candidate))
    summaries = []
    rng = random.Random(20261119)
    designs = sorted({(r["budget"],r["method"]) for r in comparisons})
    for budget,method in designs:
        subset = [r for r in comparisons if (r["budget"],r["method"]) == (budget,method)]
        tasks = sorted({r["task"] for r in subset})
        per_task = {name:mean(r["regret"] for r in subset if r["task"]==name) for name in tasks}
        draws = sorted(mean(per_task[name] for name in rng.choices(tasks,k=len(tasks)))
                       for _ in range(2000))
        summaries.append(dict(budget=budget,method=method,tasks=len(tasks),
                              comparable_decisions=len(subset),
                              coverage=mean(r["decision"]!="UNCERTAIN" for r in subset),
                              mean_regret=mean(per_task.values()),
                              task_bootstrap_interval=[draws[49],draws[1949]]))
    atomic_json(OUT/"screening-results.json", dict(
        summaries=summaries, paired_effects=paired_effects,
        generated_at=time.time(),
        unmeasurable_trials=[key for key,row in raw.items() if rows[tuple(key.split("/"))] is None],
        attempted=len(rows), measurable=sum(x is not None for x in rows.values()),
        comparisons=comparisons, checkpoint_prefix_tokens=prefix,
        budget_scope="Model tokens; first-use arms also charge prefix tokens once per source within each decision."))


if __name__ == "__main__":
    main()
