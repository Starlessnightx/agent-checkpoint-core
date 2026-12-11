"""Summarize held-out policy trials with the original candidate as control."""
import json
from statistics import mean

from forkevo_real_analysis import outcome
from forkevo_real_baselines import OUT
from minisweagent.mini_checkpoint.storage import atomic_json


def main():
    cohort = json.loads((OUT/"cohort.json").read_text())
    locked = json.loads((OUT/"frozen-revisions.json").read_text())
    raw = json.loads((OUT/"revision-results.json").read_text())
    rows = []
    for task, entry in cohort.items():
        if entry["split"] != "heldout":
            continue
        control = outcome(raw.get(f"{task}/original", {}))
        for revision in locked:
            name = f"{task}/{revision}"
            candidate = outcome(raw.get(name, {}))
            rows.append(dict(task=task, revision=revision, group=revision.rsplit("-",1)[0],
                             status=raw.get(name, {}).get("status", "missing"),
                             valid=locked[revision]["valid"], control=control, candidate=candidate,
                             delta=candidate["reward"]-control["reward"] if candidate and control else None))
    summaries = []
    for group in ("scalar","trace","paired"):
        trials = [row for row in rows if row["group"] == group]
        measured = [row for row in trials if row["delta"] is not None]
        tasks = {r["task"] for r in measured}
        effects = [mean(r["delta"] for r in measured if r["task"] == task) for task in sorted(tasks)]
        summaries.append(dict(group=group, assigned=len(trials), measured=len(measured),
                              measured_tasks=len(tasks), mean_delta=mean(effects) if effects else None,
                              improvements=sum(r["delta"]>0 for r in measured),
                              regressions=sum(r["delta"]<0 for r in measured)))
    atomic_json(OUT/"revision-analysis.json",dict(summaries=summaries, trials=rows))


if __name__ == "__main__":
    main()
