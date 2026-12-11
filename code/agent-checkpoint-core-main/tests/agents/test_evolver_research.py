from pathlib import Path

from minisweagent.evolver.effect_analyzer import compare_trajectories
from minisweagent.evolver.full_validator import summarize
from minisweagent.evolver.isolation import verify_worker_output
from minisweagent.evolver.paired_runner import compare
from minisweagent.evolver.patch_impact import check_replay_compatibility
from minisweagent.evolver.schemas import BranchResult, EvaluationCase


def test_paired_evidence_retains_local_repair_and_blocks_missing_replay(tmp_path: Path) -> None:
    raw = tmp_path / "trajectory.json"
    raw.write_text('{"messages": []}')
    case = EvaluationCase(task_id="fixture", task_digest="digest", checkpoint_id="cp",
                          baseline_version="v0", candidate_version="v1", restore_mode="exact")
    baseline = BranchResult(run_id="original", output="h0", status="completed", trajectory=str(raw),
                            task_digest="digest", verifier_digest="verifier", source_checkpoint_id="cp",
                            resume_mode="exact", rewards={"reward": 0, "target_retest": 0})
    candidate = baseline.model_copy(update={"run_id": "modified", "rewards": {"reward": 0, "target_retest": 1}})
    pair = compare(case, baseline, candidate)
    diagnostic = compare_trajectories(pair, {"activation_kind": "candidate_runtime_loaded", "regression": "detected"})
    assert diagnostic.validity == "VALID"
    assert diagnostic.activation == {"applied": None, "loaded": True, "hook": "UNKNOWN", "evidence": []}
    assert diagnostic.mechanism["change"] == "IMPROVED"
    assert diagnostic.outcome["reward_delta"] == 0
    assert diagnostic.regression["status"] == "DETECTED"
    invalid = compare(case, baseline, candidate.model_copy(update={"resume_mode": "workspace_context"}))
    assert compare_trajectories(invalid, {}).outcome["reward_delta"] is None
    assert summarize([pair, invalid]).reward_delta is None
    winning = compare(case, baseline, candidate.model_copy(update={"rewards": {"reward": 1}}))
    assert summarize([winning]).release_gate == "ACCEPT"
    assert summarize([pair]).release_gate == "HOLD"


def test_compatibility_and_scoped_trajectory_output(tmp_path: Path) -> None:
    impact = {"affects_prefix": True, "state_contract_changed": False, "earliest_safe_boundary": "before_first_query"}
    assert check_replay_compatibility(impact, True, "exact", True, 3)["restore_mode"] == "fresh"
    impact["affects_prefix"] = False
    assert check_replay_compatibility(impact, True, "exact", False, 3)["restore_mode"] == "workspace_context"
    output = tmp_path / "worker"
    output.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("fixture")
    (output / "checkpoint-result.json").symlink_to(outside)
    try:
        verify_worker_output(output, tmp_path / "store")
    except ValueError as error:
        assert "symlink" in str(error)
    else:
        raise AssertionError("An out-of-scope symlink was accepted")


def test_reflector_uses_same_two_decisions_for_candidate_and_paired_runs() -> None:
    from minisweagent.evolver.schemas import RevisionRecord
    from minisweagent.evolver.workflow import reflect

    profile = dict(validity="completed", rewards={"reward": 1}, activation="observed",
                   recurring_trigger_step_ids=[])
    assert reflect(profile, {}, False)["decision"] == "KEEP"
    assert reflect(profile | {"paired_validity": "VALID"}, {}, False)["decision"] == "KEEP"
    try:
        reflect(profile | {"paired_validity": "INVALID"}, {}, False)
    except ValueError as error:
        assert "valid evaluation" in str(error)
    else:
        raise AssertionError("Invalid paired evaluations cannot produce a decision")
    assert RevisionRecord.model_json_schema()["properties"]["decision"]["enum"] == ["KEEP", "REVISE"]
