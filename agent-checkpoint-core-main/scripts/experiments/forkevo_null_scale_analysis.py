"""Analyze same-anchor H0/H0 comparisons without counting missing rewards as zero."""
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from forkevo_null_scale import OUT, REPS, TASKS, Repository, save


def analyze(rows, low, high, common=False):
    strata = {}
    missing = Counter()
    for row in rows:
        arms = row["arms"]
        keys = ("A","B","3","6") if common else ("A",low,high)
        if not all("reward" in arms.get(key,{}) for key in keys):
            missing[row["task"]] += 1
            continue
        loss = lambda key: int(arms[key]["reward"] != arms["A"]["reward"])
        strata.setdefault(row["task"], []).append((loss(low), loss(high),arms["A"]["calls"]))
    scores = [v for group in strata.values() for v in group]
    if not scores:
        return dict(n=0, excluded=dict(missing))
    rng = random.Random(552402)
    rate = lambda group, column: statistics.mean(row[column] for row in group)
    delta = lambda group: statistics.mean(a-b for a,b,_ in group)
    groups = list(strata.values())
    bootstrap = sorted(statistics.mean(delta(rng.choices(group,k=len(group)))
                                       for group in rng.choices(groups,k=len(groups))) for _ in range(5000))
    return dict(n=len(scores), eligible_tasks=len(groups), excluded=dict(missing),
                baseline=statistics.mean(rate(g,0) for g in groups),
                candidate=statistics.mean(rate(g,1) for g in groups),
                reduction=statistics.mean(delta(g) for g in groups),
                interval95=[bootstrap[125],bootstrap[4875]],
                removed=sum(a>b for a,b,_ in scores), added=sum(a<b for a,b,_ in scores),
                median_anchor_calls=statistics.median(c for _,_,c in scores),
                by_task={key:dict(n=len(g),baseline=rate(g,0),candidate=rate(g,1))
                         for key,g in strata.items()})


def audit(rows):
    for row in rows:
        name,i,arms=row["task"],row["index"],row["arms"]
        if all("reward" in arms[key] for key in ("A", "B")):
            full = [Repository(Path(arms[key]["store"])).load_agent(arms[key]["checkpoint"])
                    for key in ("A", "B")]
            assert full[0]["config"] == full[1]["config"]
        for d in (3,6):
            arm=arms.get(str(d),{})
            if "reward" not in arm:
                continue
            trial=OUT/"trials"/f"scale-{name}-{i:02d}-cp{d}-{arm['attempt']}"
            request=json.loads((trial/"agent/checkpoint-work/request.json").read_text())
            native=json.loads((trial/"agent/checkpoint-result.json").read_text())
            store=Repository(Path(arm["store"]))
            actual=store.get_run(native["run_id"])
            assert actual["source_checkpoint_id"] == request["checkpoint"]
            assert actual["inherited_calls"] == d
            source=store.load_agent(request["checkpoint"])
            state=store.load_agent(arm["checkpoint"])
            assert state["config"] == source["config"]
            assert state["messages"][:len(source["messages"])] == source["messages"]


def main():
    rows=[json.loads(path.read_text()) for path in (OUT/"units").glob("*.json")]
    audit(rows)
    result=dict(units=len(rows),scheduled=len(TASKS)*REPS,late_vs_full=analyze(rows,"B","6"),
                early_vs_full=analyze(rows,"B","3"),late_vs_early=analyze(rows,"3","6"),
                early_vs_full_common=analyze(rows,"B","3",True),late_vs_full_common=analyze(rows,"B","6",True))
    save(OUT/"analysis.json",result)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
