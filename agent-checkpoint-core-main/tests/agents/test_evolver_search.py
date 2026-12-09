"""Contracts for evidence, version lineage, and interrupted scheduler receipts."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from minisweagent.evolver.anchor_discovery import validate_anchors
from minisweagent.evolver.dag_merger import MergeConflict, merge
from minisweagent.evolver.harness_dag import HarnessDAG
from minisweagent.evolver.schemas import SearchState
from minisweagent.evolver.search_controller import SearchController
from minisweagent.evolver.search_model import SearchModel


def test_anchor_evidence_on_success() -> None:
    context = dict(task_id="task", trajectory_hash="sha", version="root", outcome="passed",
                   events=[{"step": 1, "event_ref": "task:event-1"}, {"step": 2, "event_ref": "task:event-2"}])
    item = dict(observation_step_ids=[2], intervention_step_id=1, evidence_refs=["task:event-2"],
                behavior_summary="Retried a successful command", mechanism_hypothesis="Unneeded probe",
                target_component="observation", improvement_goal="cost", expected_effect="Reduce calls",
                confidence="high")
    anchor, = validate_anchors({"anchors": [item, item]}, **context)
    assert anchor.task_outcome == "passed" and anchor.intervention_step_id == 1
    for change in ({"intervention_step_id": 999}, {"observation_step_ids": [999]},
                   {"evidence_refs": ["other:event-2"]}, {"checkpoint_id": "fake"}):
        with pytest.raises(ValueError):
            validate_anchors({"anchors": [item | change]}, **context)


def test_merge_preserves_sources_and_lineage(tmp_path: Path) -> None:
    source = tmp_path / "src/minisweagent"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    dag = HarnessDAG(tmp_path / "search")
    root = dag.add(tmp_path, {"agent": {"step_limit": 20, "system_template": "original"}})
    left = dag.add(tmp_path, {"agent": {"step_limit": 20, "system_template": "left"}}, parent=root.version_id, kind="proposal")
    right = dag.add(tmp_path, {"agent": {"step_limit": 20, "system_template": "original", "extra": "right"}},
                    parent=root.version_id, kind="proposal")
    joined = merge(dag, left.version_id, right.version_id)
    assert dag.common_ancestor(left.version_id, right.version_id) == root.version_id
    assert dag.ancestors(joined.version_id) == {root.version_id, left.version_id, right.version_id}
    assert merge(dag, left.version_id, right.version_id).version_id == joined.version_id
    conflict = dag.add(tmp_path, {"agent": {"step_limit": 20, "system_template": "conflict"}}, parent=root.version_id, kind="proposal")
    with pytest.raises(MergeConflict):
        merge(dag, left.version_id, conflict.version_id)
    restored = HarnessDAG(dag.root)
    restored.verify()
    assert restored.ancestors(joined.version_id) == {root.version_id, left.version_id, right.version_id}
    assert Path(left.config_ref).is_file()


def test_replaying_round_receipt_preserves_full_epoch_count(tmp_path: Path) -> None:
    controller = SearchController.__new__(SearchController)
    controller.output = tmp_path
    controller.spec = {"full_epoch": {"every_evolution_rounds": 2}}
    controller.dag = HarnessDAG(tmp_path)
    controller.state = SearchState(best_harness_id="root")
    controller.model = SearchModel(tmp_path / "roles", {}, 1, 1)
    controller.tasks = {"exploration": []}
    candidate = SimpleNamespace(version_id="candidate", status="CANDIDATE")
    valid = SimpleNamespace(validity="VALID")
    controller.commit_round("receipt", valid, candidate, {"decision": "KEEP"})
    assert controller.state.evolution_round == controller.state.evaluated_rounds_since_full == 1
    controller.state.evaluated_rounds_since_full = 0
    controller.state.pending_full_ids.clear()
    candidate.status = "GLOBALLY_VERIFIED"
    controller.commit_round("receipt", valid, candidate, {"decision": "KEEP"})
    assert controller.state.evolution_round == 1
    assert controller.state.evaluated_rounds_since_full == 0
    assert controller.state.pending_full_ids == []
    for key in ("revision-a", "revision-b"):
        controller.commit_round(key, valid, SimpleNamespace(version_id=key, status="CANDIDATE"), {"decision": "REVISE"})
    assert controller.due()
    assert controller.state.evolution_round == 3
    assert controller.state.pending_full_ids == []


def test_source_hypothesis_without_anchors_creates_fresh_cases() -> None:
    from minisweagent.evolver.anchor_grouping import build_job

    tasks = {key: {"task_id": key, "task_path": key, "store_path": key, "task_digest": key,
                   "verifier_digest": key} for key in ("alpha", "beta")}
    hypothesis = dict(hypothesis="Avoid duplicate output", target_component="observation",
                      expected_effect="Fewer tokens", objective_metrics=["tokens"])
    job, group = build_job(epoch=0, version="root", mode="candidate_first", hypothesis=hypothesis,
                           anchor_ids=[], anchors={}, tasks=tasks,
                           rollouts={key: {"version_id": "root"} for key in tasks}, maximum=2,
                           minimum=2, include_controls=True, attempts=3, prefer_exact=True)
    assert job.evaluation_plan == "fresh_required"
    assert {case.task_id for case in group.cases} == set(tasks)
    assert all(case.restore_mode == "fresh" and case.source_checkpoint_id is None for case in group.cases)


def test_reflector_cannot_review_inconclusive_group(tmp_path: Path) -> None:
    from minisweagent.evolver.schemas import GroupEvaluation

    profile = GroupEvaluation(parent_version_id="root", candidate_version_id="candidate", group_id="group",
                              case_results=[], valid_case_ids=[], invalid_case_ids=["bad"], activated_case_ids=[],
                              task_deltas={}, cost_deltas={}, evidence_index={}, validity="INCONCLUSIVE")
    controller = SearchController.__new__(SearchController)
    model = SearchModel(tmp_path, {}, 0, 1)
    with pytest.raises(ValueError, match="requires a valid group"):
        controller.reflect(model.scope("reflection"), profile, {}, SimpleNamespace(version_id="candidate"))
    assert model.usage() == (0, 0)


def test_prefix_or_checkpoint_contract_changes_force_fresh() -> None:
    from minisweagent.evolver.group_evaluator import requires_fresh
    from minisweagent.evolver.schemas import CheckpointCase

    case = CheckpointCase(case_id="task/a", task_id="task", task_path="/task", store_path="/store",
                          task_digest="task-sha", verifier_digest="verifier-sha", restore_mode="exact",
                          source_checkpoint_id="cp", model_call=1)
    assert requires_fresh(case, {"hook": "source_patch"}, {"affects_prefix": True}, False)
    assert requires_fresh(case, {"hook": "source_patch"}, {"state_contract_changed": True}, False)
    assert requires_fresh(case, {"hook": "source_patch"}, {}, False)
    assert not requires_fresh(case, {"hook": "observation_template"}, {}, False)


def test_merge_requires_both_gains_and_no_control_regression() -> None:
    from minisweagent.evolver.dag_merger import retained_benefits

    parents = [{"task_deltas": {"alpha": 1}}, {"task_deltas": {"beta": 1}}]
    profile = {"validity": "VALID", "task_deltas": {"alpha": 1, "beta": 1, "normal": 0}}
    assert retained_benefits(profile, parents, None) == ({"alpha", "beta"}, True)
    assert not retained_benefits(profile | {"task_deltas": {"alpha": 1, "beta": 0}}, parents, None)[1]
    assert not retained_benefits(profile | {"task_deltas": {"alpha": 1, "beta": 1, "normal": -1}}, parents, None)[1]


def test_discovery_keeps_evidence_from_separate_trajectory_windows(tmp_path: Path) -> None:
    from minisweagent.evolver.analysis import save
    from minisweagent.evolver.anchor_discovery import discover

    path = tmp_path / "trajectory.json"
    save(path, {"messages": [{"role": "assistant", "content": "Inspect inputs",
                             "extra": {"actions": [{"command": "ls inputs"}]}} for _ in range(4)]})
    windows = []

    def endpoint(operation: str, role: str, prompt: str, context: dict, validator) -> dict:
        assert role == "proposer_a"
        if operation.startswith("consolidate:"):
            return validator({"anchor_ids": [a["anchor_id"] for a in context["anchors"]]})
        assert context["task_outcome"] == "passed"
        event = context["events"][1]
        windows.append(event["step"])
        return validator({"anchors": [dict(observation_step_ids=[event["step"]], intervention_step_id=event["step"],
            evidence_refs=[event["event_ref"]], behavior_summary="Repeated listing", improvement_goal="cost",
            mechanism_hypothesis="Repeated probe", target_component="observation", expected_effect="Fewer calls",
            confidence="high")]})

    anchors = discover(path, "task", "version", 1, endpoint, stage_size=2)
    assert windows == [2, 4]
    assert [anchor.evidence_refs for anchor in anchors] == [["task:event-2"], ["task:event-4"]]


def test_pool_staleness_requires_evidence_and_cap_survives_reload(tmp_path: Path) -> None:
    from minisweagent.evolver.analysis import save

    controller = SearchController.__new__(SearchController)
    controller.output = tmp_path
    controller.spec = {"full_epoch": {"min_usable_exploration_tasks": 1}}
    controller.state = SearchState(best_harness_id="root", evolution_round=2)
    controller.tasks = {"exploration": [{}]}
    trajectory = tmp_path / "trajectory.json"
    save(trajectory, {})
    epoch = tmp_path / "epochs" / "1"
    pool = epoch / "checkpoint-pool.json"
    rollout = {"status": "completed", "trajectory": str(trajectory), "version_id": "root"}
    save(pool, {"task": rollout})
    assert controller.checkpoint_pool_staleness(1) == []
    job = tmp_path / "jobs" / "group"
    save(job / "checkpoint-group.json", {"source_epoch_id": 1, "provenance": {"version": "root"}})
    record = {"case": {"task_id": "task", "source_checkpoint_id": "cp"},
              "attempts": [{"checkpoint": "cp", "validity": "INVALID", "failure_kind": "CHECKPOINT_INCOMPATIBLE"},
                           {"checkpoint": None, "validity": "VALID"}]}
    save(job / "round-0/group-evaluation.json", {"case_results": [record]})
    assert controller.checkpoint_pool_staleness(1) == ["checkpoint_incompatibility"]
    record["attempts"].append({"checkpoint": "alternate", "validity": "VALID"})
    save(job / "round-1/group-evaluation.json", {"case_results": [record]})
    assert controller.checkpoint_pool_staleness(1) == []
    save(pool, {"task": rollout | {"version_id": "old", "status": "failed"}})
    assert set(controller.checkpoint_pool_staleness(1)) == {
        "source_harness_changed", "insufficient_usable_rollouts",
    }
    save(epoch / "schedule.json", {"starting_round": 2, "trigger": "stale_checkpoint_pool"})
    assert controller.stalled_refreshes(1) == 1
    controller.state.evolution_round += 1
    assert controller.stalled_refreshes(1) == 0


def test_active_dag_keeps_all_valid_keep_candidates(tmp_path: Path) -> None:
    package = tmp_path / "src/minisweagent"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    controller = SearchController.__new__(SearchController)
    controller.output = tmp_path / "search"
    controller.dag = HarnessDAG(controller.output)
    controller.model = SearchModel(tmp_path / "roles", {}, 1, 1)
    controller.tasks = {"exploration": []}
    dag = controller.dag
    root = dag.add(tmp_path, {"name": "root"})
    controller.state = SearchState(best_harness_id=root.version_id)
    draft = dag.add(tmp_path, {"name": "draft"}, parent=root.version_id, kind="proposal")
    valid = SimpleNamespace(validity="VALID")
    controller.commit_round("draft", valid, draft, {"decision": "REVISE"})
    assert not draft.active
    for index in range(8):
        candidate = dag.add(tmp_path, {"name": f"v{index}"}, parent=draft.version_id, kind="revision")
        controller.commit_round(f"v{index}", valid, candidate, {"decision": "KEEP"})
    controller.commit_round("invalid", SimpleNamespace(validity="INCONCLUSIVE"), draft, {"decision": "KEEP"})
    view = dag.export(retained_only=True)
    assert len(view["versions"]) == 9
    assert set(view["versions"]) == {root.version_id, *controller.state.pending_full_ids}
    assert len(view["edges"]) == 8
    assert all(edge["parent"] == root.version_id and edge["kind"] == "retained_lineage" for edge in view["edges"])
    assert draft.version_id in dag.export()["versions"]
    assert Path(draft.config_ref).is_file()


def test_merge_requires_each_activated_mechanism_even_with_zero_reward_delta() -> None:
    from minisweagent.evolver.dag_merger import retained_benefits

    def record(key, role, observations):
        return {"case": {"case_id": key, "task_id": key, "role": role}, "validity": "VALID",
                "reward_delta": 0, "mechanism_evidence": observations,
                "effect": {"mechanism": {"change": "UNKNOWN"}, "regression": {"status": "NOT_FOUND"}}}

    active = {"activated": True, "observation": "target_retest_passed",
              "successful_retest": True, "recurring": False}
    timeout = active | {"descriptor_id": "timeout"}
    recovery = active | {"descriptor_id": "recovery"}
    control = record("normal", "control", [])
    parents = [{"task_deltas": {"a": 0}, "case_results": [record("a", "target", [timeout]), control]},
               {"task_deltas": {"b": 0}, "case_results": [record("b", "target", [recovery])]}]
    merged = {"validity": "VALID", "task_deltas": {"a": 0, "b": 0, "normal": 0},
              "case_results": [record("a", "target", [timeout]), record("b", "target", [recovery]), control]}
    assert retained_benefits(merged, parents, None) == ({"a", "b"}, True)
    assert not retained_benefits(merged | {"case_results": [
        record("a", "target", [timeout]), record("b", "target", [timeout]), control]}, parents, None)[1]
    assert not retained_benefits(merged | {"case_results": merged["case_results"][:2]}, parents, None)[1]
    regressed = control | {"effect": {"regression": {"status": "DETECTED"}}}
    assert not retained_benefits(merged | {"case_results": [*merged["case_results"][:2], regressed]}, parents, None)[1]


def test_failure_events_keep_failure_kind_and_deduplicate(tmp_path: Path) -> None:
    import json

    from minisweagent.evolver.schemas import FailureRecord

    controller = SearchController.__new__(SearchController)
    controller.output = tmp_path
    controller.state = SearchState(best_harness_id="root")
    timeout = FailureRecord(kind="SOURCE_DISCOVERY_ERROR", operation="epoch:0", attempt=1, detail="Timed out")
    patch = FailureRecord(kind="PATCH_APPLY_ERROR", operation="candidate", attempt=1, detail="Invalid diff")
    for record in (timeout, patch, patch):
        controller.failure(record)
    events = [json.loads(line) for line in (tmp_path / "search-events.jsonl").read_text().splitlines()]
    assert [(item["type"], item["kind"]) for item in events] == [
        ("failure", "SOURCE_DISCOVERY_ERROR"), ("failure", "PATCH_APPLY_ERROR")]
    assert controller.state.patch_attempts == 1


def test_reflection_recovers_with_verifier_evidence_after_transport_failure() -> None:
    from minisweagent.evolver.schemas import GroupEvaluation
    from minisweagent.evolver.workflow import ModelTransportError

    profile = GroupEvaluation(parent_version_id="parent", candidate_version_id="candidate", group_id="group",
                              case_results=[], valid_case_ids=["case"], invalid_case_ids=[],
                              activated_case_ids=["case"], task_deltas={"case": 1}, cost_deltas={},
                              evidence_index={"case/verifier": {"reward_delta": 1}, "case/h1:event-1": {"text": "event"}},
                              validity="VALID")

    def endpoint(operation, role, prompt, context, validator):
        assert role == "reflector"
        if operation == "reflection":
            raise ModelTransportError("MODEL_TRANSPORT_ERROR: TimeoutError")
        assert operation == "reflection_from_verifiers"
        assert set(context["evidence_index"]) == {"case/verifier"}
        assert context["activated_case_ids"] == ["case"]
        return validator({"decision": "KEEP", "reason": "Verified", "evidence_refs": ["case/verifier"]})

    controller = SearchController.__new__(SearchController)
    candidate = SimpleNamespace(version_id="candidate")
    assert controller.reflect(endpoint, profile, {}, candidate)["decision"] == "KEEP"
