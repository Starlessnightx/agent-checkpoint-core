"""Fixed-suite validation and separately recorded exploration refreshes."""

from pathlib import Path

from minisweagent.evolver.analysis import save
from minisweagent.evolver.full_validator import summarize
from minisweagent.evolver.paired_runner import branch
from minisweagent.evolver.schemas import CheckpointCase


def validate_suite(evaluator, baseline, candidate, tasks: list[dict], scope: str,
                   repeats: int, directory: Path, *, cost_metric: str | None = None) -> dict:
    pairs, invalid = [], []
    for task in tasks:
        case = CheckpointCase(case_id=f"{scope}/{task['task_id']}", **task, compatibility_reason="Fixed suite")
        for repeat in range(repeats):
            pair, _, attempts = evaluator.pair(baseline, candidate, case, f"{scope}:{task['task_id']}:{repeat}",
                                               fresh=True)
            if pair and pair.validity == "VALID":
                pairs.append(pair)
            else:
                invalid.append({"task_id": task["task_id"], "repeat": repeat, "attempts": attempts})
    result = summarize(pairs).model_dump(mode="json")
    if invalid or not tasks:
        result.update(validity="INCONCLUSIVE", reward_delta=None, release_gate="HOLD")
    if (result["validity"] == "VALID" and cost_metric and not result["regressions"]
            and result["reward_delta"] == 0 and result["cost_delta"].get(cost_metric, 0) < 0):
        result["release_gate"] = "ACCEPT"
    result["invalid"] = invalid
    result["baseline_version"] = baseline.version_id
    result["candidate_version"] = candidate.version_id
    save(directory / "full-evaluation.json", result)
    return result


def refresh(evaluator, version, tasks: list[dict], epoch: int, directory: Path) -> dict:
    records = {}
    for task in tasks:
        case = CheckpointCase(case_id=f"refresh-{epoch}/{task['task_id']}", **task)
        report = evaluator.rollout(version, case, f"refresh:{epoch}:{task['task_id']}")
        records[task["task_id"]] = report | {"metrics": branch(report, Path(task["store_path"])).metrics}
        save(directory / "checkpoint-pool.json", records)
    return records
