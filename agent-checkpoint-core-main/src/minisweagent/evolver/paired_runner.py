"""Compare independent Harbor branches under one versioned evaluation protocol."""

from pathlib import Path

import yaml

from minisweagent.evolver.adapters import ExecutorAdapter, HarborExecutor
from minisweagent.evolver.schemas import BranchResult, EvaluationCase, PairedResult


def branch(report: dict, store: Path) -> BranchResult:
    from minisweagent.mini_checkpoint.repository import Repository

    score = report["score"]
    run_id = report.get("run_id")
    metrics = Repository(store).get_run(run_id)["metrics"] if run_id else {}
    fields = {key: report.get(key) for key in BranchResult.model_fields
              if key not in {"schema_version", "metrics", "rewards", "task_digest"}}
    return BranchResult(**fields, rewards=score.get("rewards"), task_digest=score.get("task_digest"),
                        metrics=metrics or {})


def compare(case: EvaluationCase, baseline: BranchResult, candidate: BranchResult) -> PairedResult:
    fresh = case.restore_mode == "fresh"
    checks = {
        "independent_runs": bool(baseline.run_id and candidate.run_id and baseline.run_id != candidate.run_id),
        "same_task": baseline.task_digest == candidate.task_digest == case.task_digest,
        "same_verifier": bool(baseline.verifier_digest and baseline.verifier_digest == candidate.verifier_digest),
        "same_source": baseline.source_checkpoint_id == candidate.source_checkpoint_id == case.checkpoint_id,
        "same_restore_mode": baseline.resume_mode == candidate.resume_mode == case.restore_mode,
        "strict_replay": fresh or case.restore_mode == "exact",
        "both_scored": all(r.status == "completed" and r.rewards is not None and "reward" in r.rewards
                           for r in (baseline, candidate)),
        "both_trajectories": all(r.trajectory and Path(r.trajectory).is_file() for r in (baseline, candidate)),
    }
    return PairedResult(case=case, baseline=baseline, candidate=candidate,
                        validity="VALID" if all(checks.values()) else "INVALID", checks=checks)


def protocol_config(path: Path) -> dict:
    settings = yaml.safe_load(path.read_text())
    fields = ("step_limit", "cost_limit", "wall_time_limit_seconds", "max_consecutive_format_errors")
    limits = {key: settings.get("agent", {}).get(key) for key in fields}
    model = {key: value for key, value in settings["model"].items() if key != "observation_template"}
    return {"budget": limits, "executor": model}


def run_pair(case: EvaluationCase, *, task: Path, store: Path, output: Path,
             baseline: dict, candidate: dict, executor: ExecutorAdapter | None = None) -> PairedResult:
    backend = executor or HarborExecutor()

    before, after = baseline.get("config"), candidate.get("config")
    if before and after and protocol_config(before) != protocol_config(after):
        raise ValueError("Paired runs require identical Executor and Agent budget settings")
    common = dict(task=task, store=store, checkpoint=case.checkpoint_id, tail_policy="discard-in-isolated-clone")
    original = backend.run_task(output=output / "h0", **(common | baseline))
    patched = backend.run_task(output=output / "h1", **(common | candidate))
    return compare(case, branch(original, store), branch(patched, store))
