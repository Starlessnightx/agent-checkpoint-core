"""Group compatible opportunities and bound each evaluation cohort."""

from minisweagent.evolver.checkpoint_pool import match
from minisweagent.evolver.harness_dag import identity
from minisweagent.evolver.schemas import BehaviorAnchor, CheckpointGroup, ProposalJob


def group_anchors(anchors: list[BehaviorAnchor], call, *, maximum: int, grouping: bool = True) -> list[dict]:
    indexed = {anchor.anchor_id: anchor for anchor in anchors}
    if not grouping:
        return [dict(anchor_ids=[a.anchor_id], mechanism=a.mechanism_hypothesis, component=a.target_component,
                     rationale="Single-anchor protocol", controls=[]) for a in anchors[:maximum]]
    if not indexed:
        return []

    def validate(value: dict) -> dict:
        groups = value["groups"]
        if not isinstance(groups, list):
            raise ValueError("Expected groups")
        for group in groups:
            ids = group["anchor_ids"]
            if not ids or set(ids) - indexed.keys():
                raise ValueError("Group cites unknown anchors")
            if any(not isinstance(group[key], str) or not group[key].strip()
                   for key in ("mechanism", "component", "rationale")) or not isinstance(group["controls"], list):
                raise ValueError("Incomplete shared-mechanism evidence")
        return {"groups": groups[:maximum]}

    return call("groups", "proposer_a",
        'Type A / group_anchors. Group only opportunities sharing a plausible general Harness change. '
        'Return {"groups":[{"anchor_ids":[],"mechanism":"","component":"","rationale":"","controls":[]}]}. '
        'Single members and empty groups are allowed. Never reference unsupplied IDs.',
        {"anchors": [item.model_dump(mode="json") for item in anchors]}, validate)["groups"]


def build_job(*, epoch: int, version: str, mode: str, hypothesis: dict, anchor_ids: list[str],
              anchors: dict, tasks: dict, rollouts: dict, maximum: int, minimum: int,
              include_controls: bool, attempts: int, prefer_exact: bool, force_fresh: bool = False) -> tuple:
    key = identity([epoch, version, mode, hypothesis, sorted(set(anchor_ids))])
    selected = {}
    for aid in anchor_ids:
        anchor = anchors[aid]
        selected.setdefault(anchor.task_id, anchor)
    fresh = force_fresh or not selected or len(selected) < minimum
    cases = []
    has_control = include_controls and maximum > 1 and any(
        task_id not in selected and (rollout.get("score", {}).get("rewards") or {}).get("reward") == 1
        for task_id, rollout in rollouts.items()
    )
    for task_id, anchor in list(selected.items())[:maximum - int(has_control)]:
        cases.append(match(tasks[task_id], rollouts[task_id], anchor, key, role="target" if not cases else "transfer",
                           attempts=attempts, prefer_exact=prefer_exact and not fresh))
    if has_control:
        nid = next(task_id for task_id, rollout in rollouts.items() if task_id not in selected
                   and (rollout.get("score", {}).get("rewards") or {}).get("reward") == 1)
        cases.append(match(tasks[nid], rollouts[nid], None, key, role="control",
                           attempts=attempts, prefer_exact=prefer_exact and not fresh))
    if fresh:
        cases = [match(tasks[tid], rollouts[tid], selected.get(tid), key,
                       role="target" if tid in selected or not selected else "control",
                       prefer_exact=False) for tid in list(dict.fromkeys([*selected, *rollouts]))[:maximum]]
    group = CheckpointGroup(group_id=key, source_epoch_id=epoch, discovery_mode=mode,
                            mechanism_summary=hypothesis["hypothesis"], anchor_ids=anchor_ids,
                            cases=cases, coverage={"distinct_tasks": len({case.task_id for case in cases}),
                                                   "controls": sum(case.role == "control" for case in cases)},
                            provenance={"version": version, "rationale": hypothesis.get("rationale"),
                                        "requested_controls": hypothesis.get("controls", [])})
    job = ProposalJob(job_id=key, source_harness_id=version, discovery_mode=mode, checkpoint_group_id=key,
                      hypothesis=hypothesis["hypothesis"], target_component=hypothesis["target_component"],
                      expected_effect=hypothesis["expected_effect"], objective_metrics=hypothesis["objective_metrics"],
                      evaluation_plan="fresh_required" if fresh else "checkpoint_group")
    return job, group
