"""Compare checkpoint pairing with independent prefixes on open terminal repairs."""
import json
import random
import shutil
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import forkevo_constructed as base

OUT = base.OUT.with_name("forkevo-open-task")
PATCH = (
    "Before the next edit, use the terminal evidence so far to narrow down the cause. "
    "After any repair, run the project again and verify its output against the task."
)


def advance(work, state, stop):
    if not state.get("finished"):
        base.act(work, state, False, call_cap=stop)
    return state


def start(work, scene):
    return advance(work, base.fixture(work, scene), 2)


def finish(work, scene, state, arm):
    if arm == "H1" and not state.get("finished"):
        state["messages"].append({"role": "user", "content": PATCH})
    advance(work, state, 8)
    return base.finish(work, scene, state) | {"calls": state["calls"]}


def pair(job):
    method, index, scene = job
    root = OUT / method / str(index)
    saved = root / "result.json"
    if saved.exists():
        return json.loads(saved.read_text())
    if root.exists():
        root.rename(root.with_name(f"{index}-interrupted-{time.time_ns()}"))
    prefixes, arms = {}, {}
    if method == "checkpoint":
        common = root / "checkpoint"
        state = start(common, scene)
        snapshot = root / "state.json"
        snapshot.write_text(json.dumps(state))
        prefixes["shared"] = state
    for arm in random.Random(f"order/{method}/{index}").sample(["H0", "H1"], 2):
        work = root / arm
        if method == "checkpoint":
            shutil.copytree(common, work)
            state = json.loads(snapshot.read_text())
        else:
            state = start(work, scene)
            prefixes[arm] = json.loads(json.dumps(state))
        arms[arm] = finish(work, scene, state, arm)
    if method == "checkpoint" and prefixes["shared"].get("finished"):
        assert arms["H0"]["reward"] == arms["H1"]["reward"]
    row = dict(method=method, index=index, scene=scene, arms=arms, prefixes=prefixes,
               delta=arms["H1"]["reward"] - arms["H0"]["reward"])
    tmp = saved.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2))
    tmp.replace(saved)
    print(method, index, scene, row["delta"], flush=True)
    return row


def summarize(rows):
    groups = {key: [r for r in rows if r["method"] == key]
              for key in ("reference", "full", "checkpoint")}
    target = statistics.mean(r["delta"] for r in groups["reference"])
    results = {}
    for key, group in groups.items():
        estimates = [statistics.mean(r["delta"] for r in group[i:i+3])
                     for i in range(0, len(group), 3)]
        results[key] = dict(estimates=estimates, delta=statistics.mean(estimates),
                            mse=statistics.mean((x-target)**2 for x in estimates),
                            scores={arm: sum(r["arms"][arm]["reward"] for r in group)
                                    for arm in ("H0", "H1")}, n=len(group))
    rng = random.Random(20261120)
    boot = []
    strata = [[r["delta"] for r in groups["reference"] if r["scene"] % 6 == i] for i in range(6)]
    batches = list(zip(results["full"]["estimates"], results["checkpoint"]["estimates"]))
    for _ in range(5000):
        ref = statistics.mean(x for s in strata for x in rng.choices(s, k=len(s)))
        boot.append(statistics.mean((a-ref)**2-(b-ref)**2 for a,b in rng.choices(batches,k=len(batches))))
    return dict(reference=target, methods=results, mse_advantage_interval=sorted(boot)[125:4876:4750])


def main():
    # Interleave method and scene to spread any provider-side variation.
    jobs = [job for i in range(24) for job in (
        [("reference", i, 300+i), ("full", i, 600+i), ("checkpoint", i, 600+i)]
        if i < 18 else [("reference", i, 300+i)]
    )]
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(pair, jobs))
    (OUT/"summary.json").write_text(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
