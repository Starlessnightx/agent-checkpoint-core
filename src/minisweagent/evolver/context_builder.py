"""Build bounded, role-specific evidence and model contexts."""

from minisweagent.evolver.effect_analyzer import _events
from minisweagent.evolver.schemas import PairedResult, RevisionRequest
from minisweagent.evolver.trajectory import event_windows


def proposer_a(evidence: dict, source: dict | None, history: list[dict]) -> dict:
    return dict(failure_evidence=evidence, harness_source=source, revision_history=history[-3:])


def proposer_b(request: RevisionRequest, source: dict | None) -> dict:
    selected = request.model_dump(mode="json")
    prior = selected["evidence"]
    index = prior.get("evidence_index", {})
    cited = request.reflection.evidence_refs
    priority = list(dict.fromkeys([*cited, *index]))[:max(14, len(cited))]
    selected["evidence"] = {key: prior[key] for key in (
        "protocol", "activation", "paired_evidence", "outcome"
    ) if key in prior} | {"evidence_index": {key: index[key] for key in priority if key in index}}
    patch = selected["current_candidate"].get("patch", {})
    if isinstance(patch.get("diff"), str) and len(patch["diff"]) > 16000:
        patch["diff"] = patch["diff"][:16000]
        patch["diff_truncated"] = True
    selected["harness_source"] = source
    return selected


def reflector(patch: dict, *, diff: str, sources: dict, pair: PairedResult | None,
              effect: dict, evidence: dict, history: list[dict], mode: str) -> dict:
    full = mode in {"full_trajectory", "full_budget_matched"}
    structured = mode == "paired_structured"
    if full:
        protocol = {"restore_mode": "fresh", "validity": evidence.get("validity")}
    elif pair:
        protocol = pair.case.model_dump(mode="json") | {"validity": pair.validity, "checks": pair.checks}
    else:
        protocol = {"restore_mode": effect.get("resume_mode"), "validity": effect["validity"]}
    index = dict(evidence.get("evidence_index", {}))
    rewards = evidence.get("full_verifier") if full else effect["rewards"]
    index["candidate:verifier"] = rewards
    if pair and not full:
        index["baseline:verifier"] = pair.baseline.rewards
    controls = []
    for number, case in enumerate(effect.get("related_cases", [])[:5] if structured else [], 1):
        identifier = f"control:{number}:verifier"
        observed = case["effect"]
        index[identifier] = {"rewards": observed["rewards"], "regression": observed.get("regression"),
                             "evidence": case.get("evidence")}
        events = _events(case.get("trajectory"), 0)
        failures = [event["step"] for event in events if any(code not in (0, None) for code in event["returncodes"])]
        keys = failures + [event["step"] for event in events[-1:]]
        for event in event_windows(events, keys, limit=5):
            index[f"control:{number}:event-{event['step']}"] = event
        controls.append(dict(task=case["task"], kind=case["kind"], evidence_ref=identifier))
    paths = evidence.get("changed_paths") or []
    paired = {key: value for key, value in evidence.items() if key not in {
        "baseline_trajectory", "candidate_trajectory", "evidence_index", "file_evidence", "changed_paths",
    }} if structured else {}
    if structured:
        paired["changed_paths"] = paths[:32]
        paired["file_evidence"] = {path: evidence.get("file_evidence", {}).get(path, []) for path in paths[:32]}
    activation = None
    if structured:
        refs = [f"h1:event-{step}" for step in effect.get("activation_step_ids", [])]
        refs += [f"h1:message-{position}" for position in effect.get("source_message_indices", [])]
        activation = {"loaded": effect.get("activation_kind") == "candidate_runtime_loaded",
                      "hook_executed": "OBSERVED" if effect.get("activation") == "observed" else "UNKNOWN",
                      "evidence_refs": [ref for ref in refs if ref in index]}
    return dict(
        patch=patch | {"diff_excerpt": diff[:16000], "sources": {k: v[:8000] for k, v in sources.items()}},
        protocol=protocol, activation=activation, paired_evidence=paired,
        outcome={"candidate": rewards, "baseline": pair.baseline.rewards if pair and not full else None,
                 "cost": effect.get("metrics") if structured else None,
                 "regression": effect.get("regression") if structured else None, "controls": controls},
        revision_history=history[-3:], evidence_index=index,
    )
