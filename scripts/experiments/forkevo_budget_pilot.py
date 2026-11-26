"""Compare model-backed decisions under independent full-run and fork budgets."""
import json
import random

from forkevo_model_pilot import AUDIT, OUT, POLICIES, SCENARIOS, TASKS, execute, parallel, start


def cost(label, result, prefix=0):
    tokens = sum(json.loads(p.read_text())["response"]["usage"]["total_tokens"]
                 for p in AUDIT.glob(label + "-step*.json"))
    return result["calls"] + prefix + tokens / 1000


def main():
    model_data = json.loads((OUT / "model-results.json").read_text())
    checkpoints = json.loads((OUT / "results.json").read_text())["checkpoints"]

    def independent(task, scenario, rep, policy):
        label = f"budget-{task}-{scenario}-{rep}-{policy}"
        result = execute(label, start(task, scenario, 400 + rep), policy)
        return dict(source=f"{task}/{scenario}/{rep}", policy=policy, **result,
                    cost=cost(label, result))

    full = parallel(independent, [(t,s,r,p) for t in TASKS for s in SCENARIOS
                                 for r in range(2) for p in POLICIES])
    fork = []
    slots = {cp["source"]: (i, cp["state"]) for i,cp in enumerate(checkpoints)}
    for row in model_data["branches"]:
        i, state = slots[row["source"]]
        fork.append(row | {"cost": cost(f"branch-{i}-{row['policy']}", row, 1),
                           "prefix": state["calls"]})
    report = []
    for task in TASKS:
        refs = {p: sum(r["reward"] for r in model_data["reference"]
                       if r["task"] == task and r["policy"] == p) / 6 for p in POLICIES}
        for candidate in POLICIES[1:]:
            for budget in (12, 24, 48):
                for method in ("full", "random", "hook"):
                    data = full if method == "full" else fork
                    by_key = {(r["source"],r["policy"]):r for r in data if r["source"].startswith(task+"/")}
                    ids = list(dict.fromkeys(k for k,p in by_key if p == candidate))
                    random.Random(71).shuffle(ids)
                    if method == "hook":
                        ids.sort(key=lambda k: abs(int(k.split("/")[-1]) - 4))
                    spent, delta, observed = 0, 0, []
                    for key in ids:
                        if any(x.split("/")[:3] == key.split("/")[:3] for x in observed):
                            continue
                        a, b = by_key[key,"baseline"], by_key[key,candidate]
                        price = a["cost"] + b["cost"] + a.get("prefix", 0)
                        if spent + price > budget:
                            continue
                        spent += price
                        delta += b["reward"] - a["reward"]
                        observed.append(key)
                    selected = candidate if delta > 0 else "baseline"
                    report.append(dict(task=task, candidate=candidate, budget=budget, method=method,
                                       spent=spent, observed=observed,
                                       decision="KEEP" if delta>0 else "REVERT" if delta<0 else "UNCERTAIN",
                                       regret=max(refs["baseline"],refs[candidate])-refs[selected]))
    (OUT / "model-budget.json").write_text(json.dumps(dict(
        cost_definition="tool calls + tokens/1000 + full prefix and 1 unit per restore on fork",
        full_evaluation=full, decisions=report), indent=2))


if __name__ == "__main__":
    main()
