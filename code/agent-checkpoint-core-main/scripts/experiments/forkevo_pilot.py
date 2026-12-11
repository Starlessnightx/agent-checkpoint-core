"""Run a deterministic local pilot of checkpoint-based policy selection."""
import csv
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "benchmark_runs/forkevo-pilot"
TASKS = ("csv-dedup", "interval-normalization")
SCENARIOS = ("transient", "ambiguous-write", "clean")
POLICIES = ("baseline", "safe-retry", "all-retry")


def expected(task, seed):
    if task == TASKS[0]:
        rows = list(csv.reader([f"{seed},a", f"{seed},a", f"{seed + 1},b"]))
        return list(dict.fromkeys(map(tuple, rows)))
    intervals = [(seed + 2, seed + 5), (seed, seed + 3)]
    return [(min(x for x, _ in intervals), max(y for _, y in intervals))]


def start(task, scenario, seed):
    return dict(task=task, scenario=scenario, seed=seed, step=0, calls=0,
                output=[], pending=None, attempts={}, trace=[])


def advance(state, policy):
    step, scenario = state["step"], state["scenario"]
    if state["pending"] is None:
        key = str(step)
        state["attempts"][key] = state["attempts"].get(key, 0) + 1
        first = state["attempts"][key] == 1
        state["calls"] += 1
        result = "ok"
        if step == 4 and first and scenario == "transient":
            result = "temporary"
        if step == 5:
            state["output"].extend(map(list, expected(state["task"], state["seed"])))
            if first and scenario == "ambiguous-write":
                result = "ambiguous"
        state["pending"] = result
        state["trace"].append([step, result])
        return
    result = state.pop("pending")
    state["pending"] = None
    retry = (
        result == "temporary" and policy in ("safe-retry", "all-retry")
        or result == "ambiguous" and policy == "all-retry"
    )
    if retry and state["attempts"][str(step)] == 1:
        return
    # Fixed controller takes the conservative fallback on a lost read.
    if result == "temporary":
        state["step"] = 6
    else:
        state["step"] += 1


def checkpoint(state):
    return json.dumps(state, sort_keys=True)


def finish(state, policy):
    initial = state["calls"]
    while state["step"] < 6:
        advance(state, policy)
    answer = list(map(list, expected(state["task"], state["seed"])))
    return dict(reward=int(state["output"] == answer), cost=state["calls"] - initial, state=state)


def run():
    rows, fidelity, checkpoints = [], [], []
    for task in TASKS:
        for scenario in SCENARIOS:
            for rep in range(2):
                state = start(task, scenario, rep)
                for point in (1, 4, 5):
                    while state["step"] < 6 and (state["step"] < point or state["pending"] is None):
                        advance(state, "baseline")
                    if state["step"] != point:
                        continue
                    snapshot = checkpoint(state)
                    source = f"{task}/{scenario}/{rep}/{point}"
                    checkpoints.append(dict(source=source, state=json.loads(snapshot)))
                    control = finish(json.loads(snapshot), "baseline")
                    assert finish(json.loads(snapshot), "baseline") == control
                    # Also compare a live continuation at the same boundary.
                    live = start(task, scenario, rep)
                    while live["step"] < point or live["pending"] is None:
                        advance(live, "baseline")
                    assert checkpoint(live) == snapshot
                    fidelity.append(finish(live, "baseline") == control)
                    for policy in POLICIES:
                        rows.append(dict(source=source, task=task, scenario=scenario,
                                         rep=rep, point=point, policy=policy,
                                         **finish(json.loads(snapshot), policy)))
    assert all(fidelity)
    full = []
    for split, offset in (("evaluation", 100), ("reference", 200)):
        for task in TASKS:
            for scenario in SCENARIOS:
                for rep in range(2):
                    for policy in POLICIES:
                        full.append(dict(split=split, task=task, scenario=scenario, rep=rep,
                                         policy=policy, **finish(start(task, scenario, offset + rep), policy)))
    comparisons = []
    for budget in (12, 24, 48):
        for task in TASKS:
            for policy in POLICIES[1:]:
                ref = {p: sum(r["reward"] for r in full if r["split"] == "reference"
                              and r["task"] == task and r["policy"] == p) / 6
                       for p in ("baseline", policy)}
                for selector in ("full", "random", "earliest", "latest", "hook"):
                    candidates = [r for r in (full if selector == "full" else rows)
                                  if r["task"] == task and r["policy"] == policy
                                  and r.get("split", "evaluation") == "evaluation"]
                    controls = {(r["scenario"], r["rep"], r.get("point")): r
                                for r in (full if selector == "full" else rows)
                                if r["task"] == task and r["policy"] == "baseline"
                                and r.get("split", "evaluation") == "evaluation"}
                    random.Random(71).shuffle(candidates)
                    if selector in ("earliest", "latest", "hook"):
                        priority = {"earliest": 1, "latest": 5, "hook": 4}[selector]
                        candidates.sort(key=lambda r: abs(r["point"] - priority))
                    cost, deltas, observed = 0, [], []
                    for candidate in candidates:
                        key = (candidate["scenario"], candidate["rep"], candidate.get("point"))
                        if key[:2] in observed:
                            continue
                        control = controls[key]
                        pair_cost = candidate["cost"] + control["cost"]
                        if selector != "full":
                            pair_cost += candidate["point"] + 1 + 2  # Prefix and two restores.
                        if cost + pair_cost > budget:
                            continue
                        cost += pair_cost
                        observed.append(key[:2])
                        deltas.append(candidate["reward"] - control["reward"])
                    delta = sum(deltas)
                    decision = "KEEP" if delta > 0 else "REVERT" if delta < 0 else "UNCERTAIN"
                    selected = policy if decision == "KEEP" else "baseline"
                    comparisons.append(dict(task=task, policy=policy, selector=selector,
                                            budget=budget, cost=cost, decision=decision,
                                            rescue=deltas.count(1), harm=deltas.count(-1),
                                            regret=max(ref.values()) - ref[selected], reference=ref))
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(fidelity=dict(passed=sum(fidelity), total=len(fidelity)), checkpoints=checkpoints,
                  continuations=rows, full_runs=full, decisions=comparisons)
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(f"Fidelity {sum(fidelity)}/{len(fidelity)}, {len(rows)} continuations, {len(full)} full runs")
    for budget in (12, 24, 48):
        for selector in ("full", "random", "earliest", "latest", "hook"):
            group = [r for r in comparisons if r["budget"] == budget and r["selector"] == selector]
            print(budget, selector, round(sum(r["regret"] for r in group) / len(group), 3),
                  sum(r["decision"] != "UNCERTAIN" for r in group))


if __name__ == "__main__":
    run()
