"""Compare estimation error across disjoint batches of real executions."""
import json
from statistics import mean, variance

from forkevo_constructed import OUT

METHODS = ("independent","matched","checkpoint")


def main():
    schedule=json.loads((OUT/"schedule.json").read_text())
    records={}
    for phase, jobs in schedule.items():
        records[phase]=[]
        for index,_ in jobs:
            path=OUT/phase/f"{index:04d}"/"result.json"
            records[phase].append(json.loads(path.read_text()) if path.is_file() else None)
    coverage={phase:sum(row is not None for row in rows) for phase,rows in records.items()}
    refs=[row for row in records["reference"] if row is not None]
    report=dict(coverage=coverage,reference_delta=mean(r["delta"] for r in refs) if refs else None)
    if any(n!=24 for n in coverage.values()):
        print(json.dumps(report,indent=2))
        return
    ref=report["reference_delta"]
    budgets=(("tokens",(10_000,30_000,60_000)),("wall_seconds",(120,360,720)))
    results=[]
    for field,levels in budgets:
        for budget in levels:
            for method in METHODS:
                batches=[]
                for start in range(0,24,6):
                    spent=0
                    deltas=[]
                    for row in records[method][start:start+6]:
                        if spent+row[field]>budget:
                            break
                        spent+=row[field]
                        deltas.append(row["delta"])
                    batches.append(dict(samples=len(deltas),cost=spent,
                                        estimate=mean(deltas) if deltas else None))
                estimates=[r["estimate"] for r in batches if r["estimate"] is not None]
                results.append(dict(method=method,cost_unit=field,budget=budget,batches=batches,
                                    mse=mean((x-ref)**2 for x in estimates) if estimates else None,
                                    variance=variance(estimates) if len(estimates)>1 else None))
    report.update(results=results, batch_count=4, checkpoint_trigger_count=sum(
        row["triggered"] for row in records["checkpoint"]),
        note="Ex-post budget accounting charges completed pairs. Empty batches remain missing. Reference is finite.")
    (OUT/"analysis.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(coverage))


if __name__=="__main__":
    main()
