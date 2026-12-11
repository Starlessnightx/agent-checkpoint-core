"""Versioned records for Harness experiments."""

from typing import Literal

from pydantic import BaseModel, Field

Validity = Literal["VALID", "INVALID", "INCONCLUSIVE"]
RestoreMode = Literal["exact", "workspace_context", "fresh"]


class Record(BaseModel):
    schema_version: Literal[1] = 1


class PatchSpec(Record):
    parent_id: str
    hook: str
    expected_behavior: str
    diff: str = ""
    impact: dict = Field(default_factory=dict)


class EvaluationCase(Record):
    task_id: str
    task_digest: str
    checkpoint_id: str | None
    baseline_version: str
    candidate_version: str
    restore_mode: RestoreMode


class BranchResult(Record):
    run_id: str | None = None
    checkpoint_id: str | None = None
    source_checkpoint_id: str | None = None
    evaluation_id: str | None = None
    verifier_digest: str | None = None
    task_digest: str | None = None
    resume_mode: RestoreMode | None = None
    trajectory: str | None = None
    output: str
    status: str
    rewards: dict[str, float] | None = None
    runtime_revision: dict | None = None
    metrics: dict = Field(default_factory=dict)


class PairedResult(Record):
    case: EvaluationCase
    baseline: BranchResult
    candidate: BranchResult
    validity: Validity
    checks: dict[str, bool]


class EffectProfile(Record):
    validity: Validity
    activation: dict
    mechanism: dict
    outcome: dict
    regression: dict
    evidence: dict


class RevisionRecord(Record):
    parent_id: str
    revision_id: str
    previous_round_sha256: str | None
    strategy: Literal["replace_from_parent", "cumulative"] = "replace_from_parent"
    decision: Literal["KEEP", "REVISE"]
    validation: dict | None


class FullEvaluation(Record):
    validity: Validity
    pairs: list[PairedResult]
    reward_delta: float | None
    release_gate: Literal["ACCEPT", "HOLD"] = "HOLD"
    reward_delta_sd: float | None = None
    gains: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    cost_delta: dict = Field(default_factory=dict)


class Proposal(BaseModel):
    hypothesis: str = Field(min_length=1, max_length=2000)
    mechanism: str = Field(min_length=1)
    signal: str = Field(min_length=1)
    expected_behavior: str = Field(min_length=1)
    regression_risks: list[str]
    hook: Literal["observation_template", "timeout_recovery", "source_patch"] = "observation_template"
    trigger: str | None = None
    reminder: str | None = None
    policy: dict | None = None
    diff: str | None = None
    restore_mode: RestoreMode | None = None
    evidence: dict | None = None


class Reflection(BaseModel):
    decision: Literal["KEEP", "REVISE"]
    reason: str = Field(min_length=1, max_length=2000)
    evidence_refs: list[str] = Field(default_factory=list)
    preserve: list[str] = Field(default_factory=list)
    change: list[str] = Field(default_factory=list)
    revision_instruction: str | None = Field(default=None, max_length=2000)
    suggested_tests: list[str] = Field(default_factory=list)

    def check_evidence(self, available: set[str]) -> None:
        if bool((self.revision_instruction or "").strip()) != (self.decision == "REVISE"):
            raise ValueError("REVISE requires an instruction and KEEP requires an empty instruction")
        if set(self.evidence_refs) - available:
            raise ValueError("Reflection cited evidence absent from the supplied context")


class RevisionRequest(BaseModel):
    source_parent_id: str
    evaluation_baseline_id: str
    current_candidate: dict
    reflection: Reflection
    evidence: dict


class BehaviorAnchor(Record):
    anchor_id: str
    task_id: str
    trajectory_hash: str
    source_harness_id: str
    discovery_mode: Literal["trajectory_llm", "source_llm", "rule_fallback"]
    observation_step_ids: list[int] = Field(min_length=1)
    intervention_step_id: int
    behavior_summary: str
    mechanism_hypothesis: str
    target_component: str
    improvement_goal: Literal["success", "cost", "latency", "robustness", "generalization"]
    expected_effect: str
    evidence_refs: list[str]
    confidence: Literal["low", "medium", "high"]
    task_outcome: Literal["passed", "failed", "unknown"]


class CheckpointCase(Record):
    case_id: str
    task_id: str
    task_path: str
    store_path: str
    task_digest: str
    verifier_digest: str
    role: Literal["target", "transfer", "control"] = "target"
    trajectory_path: str | None = None
    trajectory_hash: str | None = None
    anchor_ids: list[str] = Field(default_factory=list)
    intervention_step_id: int | None = None
    source_checkpoint_id: str | None = None
    checkpoint_origin_version: str | None = None
    model_call: int | None = None
    resume_phase: str | None = None
    alternatives: list[str] = Field(default_factory=list)
    restore_mode: RestoreMode = "fresh"
    compatibility_reason: str = ""


class CheckpointGroup(Record):
    group_id: str
    source_epoch_id: int
    discovery_mode: Literal["anchor_first", "candidate_first", "merge"]
    mechanism_summary: str
    anchor_ids: list[str]
    cases: list[CheckpointCase]
    coverage: dict
    provenance: dict


class ProposalJob(Record):
    job_id: str
    source_harness_id: str
    discovery_mode: Literal["anchor_first", "candidate_first", "merge"]
    hypothesis: str
    target_component: str
    expected_effect: str
    objective_metrics: list[str]
    checkpoint_group_id: str | None = None
    evaluation_plan: Literal["checkpoint_group", "fresh_required"]
    status: str = "queued"


class GroupEvaluation(Record):
    parent_version_id: str
    candidate_version_id: str
    group_id: str
    case_results: list[dict]
    valid_case_ids: list[str]
    invalid_case_ids: list[str]
    activated_case_ids: list[str]
    task_deltas: dict[str, float]
    cost_deltas: dict[str, float]
    evidence_index: dict
    comparability_summary: dict = Field(default_factory=dict)
    validity: Validity


class HarnessVersion(Record):
    version_id: str
    source_hash: str
    config_hash: str
    source_ref: str
    config_ref: str
    source_parent_id: str | None = None
    merged_from_ids: list[str] = Field(default_factory=list)
    creation_type: Literal["root", "proposal", "revision", "merge"]
    patch_ids: list[str] = Field(default_factory=list)
    status: Literal["CANDIDATE", "LOCALLY_VERIFIED", "PENDING_FULL", "GLOBALLY_VERIFIED",
                    "ACCEPTED", "REJECTED", "ARCHIVED"] = "CANDIDATE"
    active: bool = True
    local_evaluation_refs: list[str] = Field(default_factory=list)
    full_evaluation_refs: list[str] = Field(default_factory=list)
    worker: bool = False


class DAGEdge(Record):
    parent: str
    child: str
    kind: Literal["source_parent", "proposal", "revision", "merge_provenance"]


class FailureRecord(Record):
    kind: str
    operation: str
    attempt: int
    detail: str
    recovered: bool = False


class SearchState(Record):
    epoch_id: int = 0
    evolution_round: int = 0
    best_harness_id: str
    active_version_ids: list[str] = Field(default_factory=list)
    pending_full_ids: list[str] = Field(default_factory=list)
    proposal_job_ids: list[str] = Field(default_factory=list)
    evaluated_rounds_since_full: int = 0
    model_calls_used: int = 0
    model_tokens_used: int = 0
    executor_tokens_used: int = 0
    task_seconds_used: float = 0
    full_rollout_count: int = 0
    patch_attempts: int = 0
    status: Literal["running", "complete", "paused"] = "running"
