"""Summarize a complete frozen trigger-cost experiment."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]/"benchmark_runs/forkevo-trigger-controlled"


def main():
    design = json.loads((ROOT/"design.json").read_text())
    trials = {}
    for scene, rep, phase in design:
        path = ROOT/phase/f"{scene}-{rep}"/"result.json"
        if not path.is_file():
            continue
        row = json.loads(path.read_text())
        assert (row["scene"], row["rep"], row["phase"]) == (scene,rep,phase)
        assert row["prefix_calls"] == (4 if phase=="full" else 2)
        for arm,result in row["arms"].items():
            assert result["reward"] in (0,1) and result["calls"] > 0
            trace = json.loads((path.parent/f"{arm}-trajectory.json").read_text())
            assert trace["triggered"] and trace["tokens"] == result["tokens"]
        trials[scene,rep,phase] = row
    print(f"{len(trials)}/{len(design)} formal trials have verifiable records")
    if len(trials)!=len(design):
        return
    pairs=[]
    for scene,rep,phase in design:
        if phase!="full":
            continue
        old,cp=(trials[scene,rep,p] for p in ("full","checkpoint"))
        pairs.append(dict(scene=scene,full=old,checkpoint=cp,
                          prefix_saved_seconds=old["prefix_seconds"]-cp["prefix_seconds"]-
                          cp["capture_seconds"]-cp["restore_seconds"],
                          wall_saved_seconds=old["wall_seconds"]-cp["wall_seconds"]))
    aggregates={}
    for phase in ("full","checkpoint"):
        rows=[row for (_,_,p),row in trials.items() if p==phase]
        aggregates[phase]=dict(prefix_calls=sum(r["prefix_calls"] for r in rows),
                               prefix_seconds=sum(r["prefix_seconds"] for r in rows),
                               capture_seconds=sum(r["capture_seconds"] for r in rows),
                               restore_seconds=sum(r["restore_seconds"] for r in rows),
                               mean_wall_seconds=mean(r["wall_seconds"] for r in rows),
                               reward_totals={a:sum(r["arms"][a]["reward"] for r in rows) for a in ("H0","H1")},
                               tokens=sum(a["tokens"] for r in rows for a in r["arms"].values()))
    report=dict(aggregates=aggregates,pairs=pairs,
                positive_net_prefix_savings=sum(r["prefix_saved_seconds"]>0 for r in pairs),
                mean_net_prefix_savings=mean(r["prefix_saved_seconds"] for r in pairs))
    (ROOT/"summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="pairs"},indent=2))


if __name__=="__main__":
    main()
