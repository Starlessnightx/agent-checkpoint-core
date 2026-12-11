"""Recompute matched and independent estimator error from raw outcomes."""
import csv
import json
import random
import statistics as stats
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/"benchmark_runs/forkevo-accuracy-real"
PHASES=("reference","independent","matched","checkpoint")


def main():
    root = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT
    found={phase:sorted((root/phase).glob("*/result.json")) for phase in PHASES}
    print({k:len(v) for k,v in found.items()})
    if not (root/"batches.json").exists():
        return
    batches=json.loads((root/"batches.json").read_text())
    reference=json.loads((root/"reference.json").read_text())
    assert len(reference)==24 and len(batches)==36
    index={}
    for phase,paths in found.items():
        for path in paths:
            row=json.loads(path.read_text())
            assert row["method"]==phase
            assert len(row["prefix"]) == (1 if phase=="checkpoint" else 2)
            assert all(len(steps)==3 for steps in row["prefix"])
            assert row["cost"] == 3*len(row["prefix"])+sum(a["actions"] for a in row["arms"].values())
            if phase=="checkpoint":
                for f in (path.parent/"snapshot").rglob("*"):
                    if f.is_file():
                        assert f.read_bytes()==(path.parent/"common"/f.relative_to(path.parent/"snapshot")).read_bytes()
                expected,prefix,trigger=json.loads((path.parent/"checkpoint.json").read_text())
                assert prefix==row["prefix"][0]
                assert all(arm["expected"]==expected for arm in row["arms"].values())

            for arm,result in row["arms"].items():
                output=path.parent/arm/"result.csv"
                contents=list(csv.reader(output.read_text().splitlines())) if output.is_file() else []
                assert int(contents==result["expected"])==result["reward"]
                assert result["trajectory"]["events"]
                assert all(x["response"]["model"]=="gpt-6.1-sol" for x in result["trajectory"]["events"])
            assert row["delta"]==row["arms"]["H1"]["reward"]-row["arms"]["H0"]["reward"]
            index.setdefault((phase,row["batch"]),[]).append(row)
    methods={}
    target=stats.mean(r["delta"] for r in reference)
    for method in PHASES[1:]:
        values=[]
        for b in range(12):
            rows=index[method,b]
            sample=next(x for x in batches if (x["method"],x["batch"])==(method,b))
            assert len(rows)==sample["n"] and sum(x["cost"] for x in rows)==sample["spent"]<=28
            estimate=stats.mean(x["delta"] for x in rows)
            assert estimate==sample["estimate"]
            values.append(estimate)
        rows=[r for (name,b),rs in index.items() if name==method for r in rs]
        methods[method]=dict(estimates=values,mse=stats.mean((x-target)**2 for x in values),
                             variance=stats.variance(values),bias=stats.mean(values)-target,
                             pairs=len(rows),actual_operations=sum(r["cost"] for r in rows),
                             tokens=sum(r["tokens"] for r in rows),
                             sum_pair_wall_seconds=sum(r["wall_seconds"] for r in rows),
                             checkpoint_io_seconds=sum(r["capture_seconds"]+r["restore_seconds"] for r in rows))
    rng=random.Random(20261120)
    strata=[[r["delta"] for r in reference if r["kinds"][0]==kind]
            for kind in ("clean","stale","absent")]
    comparisons={name:[] for name in ("independent","matched")}
    for _ in range(5000):
        ref=stats.mean(x for s in strata for x in rng.choices(s,k=len(s)))
        mse={name:stats.mean((x-ref)**2 for x in rng.choices(row["estimates"],k=12))
             for name,row in methods.items()}
        for name,draws in comparisons.items():
            draws.append(mse[name]-mse["checkpoint"])
    intervals={name:[sorted(draws)[124],sorted(draws)[4874]] for name,draws in comparisons.items()}
    sensitivity=[]
    for unit,levels in (("tokens",(6000,12000,24000)),("wall_seconds",(30,60,120))):
        for budget in levels:
            for method in PHASES[1:]:
                values=[]
                for b in range(12):
                    spent=0
                    observed=[]
                    for row in sorted(index[method,b],key=lambda r:r["index"]):
                        if spent+row[unit]>budget:
                            break
                        spent+=row[unit]
                        observed.append(row["delta"])
                    if observed:
                        values.append(stats.mean(observed))
                sensitivity.append(dict(unit=unit,budget=budget,method=method,
                                        available_batches=len(values),
                                        mse=stats.mean((x-target)**2 for x in values) if values else None))
    report=dict(reference=target,methods=methods,bootstrap_mse_advantage_intervals=intervals,
                posthoc_truncated_cost_sensitivity=sensitivity)
    (root/"audited-summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
