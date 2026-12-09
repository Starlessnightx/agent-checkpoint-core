"""Bind evidence to real decision boundaries from the original run."""

from pathlib import Path

from minisweagent.evolver.anchor_discovery import trajectory_evidence
from minisweagent.evolver.harness_dag import identity
from minisweagent.evolver.schemas import BehaviorAnchor, CheckpointCase
from minisweagent.mini_checkpoint.repository import Repository


def match(task: dict, rollout: dict, anchor: BehaviorAnchor | None, group: str, *, role: str,
          attempts: int = 3, prefer_exact: bool = True) -> CheckpointCase:
    path = rollout.get("trajectory")
    checksum, events = trajectory_evidence(Path(path), task["task_id"]) if path else (None, [])
    if anchor and (anchor.task_id != task["task_id"] or anchor.trajectory_hash != checksum
                   or anchor.source_harness_id != rollout["version_id"]):
        raise ValueError("Anchor does not identify this rollout")
    point = anchor.intervention_step_id if anchor else events[-1]["step"] if events else None
    calls = {event["step"]: event["model_call"] for event in events}
    ancestors = []
    if point is not None and prefer_exact and rollout.get("checkpoint_id"):
        repo = Repository(Path(task["store_path"]))
        expected_path = repo.root / "runs" / rollout["run_id"] / "trajectory.json"
        if Path(path).resolve() != expected_path.resolve():
            raise ValueError("Trajectory path does not belong to the source run")
        tip = repo.get_checkpoint(rollout["checkpoint_id"])
        if tip["run_id"] != rollout["run_id"]:
            raise ValueError("Checkpoint does not originate from this rollout")
        recorded = repo._one("tasks", tip["task_id"])
        if recorded["dataset_revision"] != task["task_digest"] or recorded["verifier_digest"] != task["verifier_digest"]:
            raise ValueError("Checkpoint task or verifier provenance differs")
        ancestors = [node for node in repo.ancestors(tip["id"], limit=10000)
                     if node["run_id"] == rollout["run_id"] and node["can_continue_recorded_dependencies"]
                     and node["resume_phase"] == "next_query"
                     and node["model_call_count"] < calls[point]][:attempts]
    source = ancestors[0] if ancestors else None
    return CheckpointCase(
        case_id=identity([group, task["task_id"], role, point]), **task,
        trajectory_path=path, trajectory_hash=checksum, intervention_step_id=point,
        role=role, anchor_ids=[anchor.anchor_id] if anchor else [],
        checkpoint_origin_version=rollout["version_id"],
        source_checkpoint_id=source["id"] if source else None,
        model_call=source["model_call_count"] if source else None,
        resume_phase=source["resume_phase"] if source else None,
        alternatives=[node["id"] for node in ancestors[1:]],
        restore_mode="exact" if source else "fresh",
        compatibility_reason="Verified ancestor before intervention" if source else "No eligible checkpoint boundary",
    )
