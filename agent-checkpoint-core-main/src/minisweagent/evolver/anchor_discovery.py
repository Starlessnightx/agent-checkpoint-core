"""Discover evidence-backed opportunities in successes and failures."""

import hashlib
from pathlib import Path

from minisweagent.evolver.analysis import read
from minisweagent.evolver.schemas import BehaviorAnchor
from minisweagent.evolver.trajectory import parse

ANCHOR_INSTRUCTIONS = """Type A / discover_anchors. Return {"anchors": [...]}. Each item needs
observation_step_ids, intervention_step_id, behavior_summary, mechanism_hypothesis, target_component,
improvement_goal (success, cost, latency, robustness, generalization), expected_effect
and confidence (low, medium, high). Select step numbers from the supplied events. Omit evidence_refs; the runner derives them. Intervention must be at or before
the earliest observation. Include inefficiencies in successful tasks. An empty list is valid."""


def trajectory_evidence(trajectory: Path, task_id: str) -> tuple[str, list[dict]]:
    raw = trajectory.read_bytes()
    steps, _ = parse(read(trajectory))
    events = [
        dict(step=step["step_id"], model_call=step["model_call"], message_index=step["message_index"],
             event_ref=f"{task_id}:event-{step['step_id']}",
             commands=[call["command"][:400] for call in step["tool_calls"][:4]],
             observations=[{"returncode": obs["returncode"], "excerpt": obs["text"][:500],
                            "raw_length": obs["raw_length"],
                            "raw_output": obs["raw_output"][:2000] if isinstance(obs["raw_output"], str) else None,
                            "raw_output_available": isinstance(obs["raw_output"], str),
                            "raw_output_length": len(obs["raw_output"]) if isinstance(obs["raw_output"], str) else None,
                            "agent_visible_output": obs["agent_visible_output"][:2000]} for obs in step["observations"][:3]],
             reads=step["read_paths"][:12], writes=step["write_paths"][:12], errors=step["error_tags"])
        for step in steps
    ]
    return hashlib.sha256(raw).hexdigest(), events


def validate_anchors(raw: dict, *, task_id: str, trajectory_hash: str, version: str, outcome: str,
                     events: list[dict], mode: str = "trajectory_llm") -> list[BehaviorAnchor]:
    index = {event["step"]: event["event_ref"] for event in events}
    anchors = []
    for item in raw["anchors"]:
        if "checkpoint_id" in item or "model_call" in item:
            raise ValueError("The model may nominate steps only")
        observations = item["observation_step_ids"]
        intervention = item["intervention_step_id"]
        if not observations or not set(observations) <= index.keys() or intervention not in index:
            raise ValueError("Anchor cites an unknown execution step")
        expected = sorted({index[step] for step in observations})
        if intervention > min(observations):
            raise ValueError("Intervention must be at or before the earliest observation step")
        if "evidence_refs" in item and set(item["evidence_refs"]) != set(expected):
            raise ValueError("Supplied event references do not match the observation steps; omit evidence_refs")
        identity = hashlib.sha256(repr((task_id, trajectory_hash, intervention,
                                        tuple(sorted(set(observations))), item["target_component"],
                                        item["mechanism_hypothesis"])).encode()).hexdigest()
        anchor = BehaviorAnchor.model_validate(item | dict(
            anchor_id=identity, task_id=task_id, trajectory_hash=trajectory_hash, source_harness_id=version,
            discovery_mode=mode, task_outcome=outcome, evidence_refs=expected,
        ))
        anchors.append(anchor)
    return list({anchor.anchor_id: anchor for anchor in anchors}.values())


def discover(trajectory: Path, task_id: str, version: str, reward: float | None, call, *,
             stage_size: int = 15, maximum: int = 6, llm: bool = True, metrics: dict | None = None) -> list[BehaviorAnchor]:
    trajectory_hash, events = trajectory_evidence(trajectory, task_id)
    outcome = "unknown" if reward is None else "passed" if reward == 1 else "failed"
    fields = dict(task_id=task_id, trajectory_hash=trajectory_hash, version=version, outcome=outcome)
    anchors = []
    if llm:
        for offset in range(0, len(events), stage_size):
            window = events[offset:offset + stage_size]
            def validator(result: dict) -> dict:
                return {"anchors": [
                    item.model_dump(mode="json") for item in validate_anchors(result, events=window, **fields)
                ]}
            result = call(f"anchors:{task_id}:{offset}", "proposer_a", ANCHOR_INSTRUCTIONS,
                          {"task_outcome": outcome, "metrics": metrics or {}, "events": window}, validator)
            anchors.extend(result["anchors"][:maximum])
        if len(anchors) > 1:
            choices = {item["anchor_id"]: item for item in anchors}
            def consolidate(value: dict) -> dict:
                ids = value["anchor_ids"]
                if not isinstance(ids, list) or set(ids) - choices.keys():
                    raise ValueError("Unknown consolidation anchor")
                return {"anchors": [choices[key] for key in dict.fromkeys(ids)]}
            anchors = call(f"consolidate:{task_id}", "proposer_a",
                           'Type A / consolidate_anchors. Deduplicate and prioritize verified input IDs. Return {"anchor_ids":[]}.',
                           {"anchors": anchors}, consolidate)["anchors"]
    else:
        rules = [dict(observation_step_ids=[event["step"]], intervention_step_id=event["step"],
                      evidence_refs=[event["event_ref"]], behavior_summary=", ".join(event["errors"]),
                      mechanism_hypothesis="Tool error is visible; underlying cause is unconfirmed",
                      target_component="tool_execution", improvement_goal="robustness",
                      expected_effect="Reduce repeated tool failures", confidence="low")
                 for event in events if event["errors"]]
        anchors = [item.model_dump(mode="json") for item in validate_anchors(
            {"anchors": rules}, events=events, mode="rule_fallback", **fields)]
    return [BehaviorAnchor.model_validate(item) for item in anchors[:maximum]]
