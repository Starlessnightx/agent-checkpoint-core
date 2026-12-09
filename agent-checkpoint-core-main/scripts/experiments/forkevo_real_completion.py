"""Audit completion of all three real-workload stages."""
import json

from forkevo_real_baselines import OUT


def read(name, default):
    path = OUT / name
    return json.loads(path.read_text()) if path.is_file() else default


def main():
    cohort = read("cohort.json", {})
    baselines = read("baseline-status.json", {})
    screening = read("screening-results.json", {})
    selectors = read("selector-results.json", [])
    revisions = read("frozen-revisions.json", {})
    revision_trials = read("revision-results.json", {})
    heldout = {name for name, setup in cohort.items() if setup["split"] == "heldout"}
    expected_revision = {f"{task}/{policy}" for task in heldout for policy in ("original", *revisions)}
    groups = {arm: sum(key.startswith(arm+"-") for key in revisions) for arm in ("scalar","trace","paired")}
    report = {
        "baselines_recorded": len(baselines),
        "baseline_tasks_missing": sorted(set(cohort)-set(baselines)),
        "screening_attempts": screening.get("attempted", 0),
        "screening_measurable": screening.get("measurable", 0),
        "screening_comparisons": len(screening.get("comparisons", [])),
        "selector_comparisons": len(selectors),
        "revision_proposals": groups,
        "revision_trials_missing": sorted(expected_revision-set(revision_trials)),
        "revision_trials_recorded": len(revision_trials),
        "revision_trials_with_verifier_reward": sum(
            row.get("score",{}).get("rewards") is not None for row in revision_trials.values()),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
