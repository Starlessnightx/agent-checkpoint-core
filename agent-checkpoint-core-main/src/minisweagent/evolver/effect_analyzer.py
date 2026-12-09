"""Explain behavioral differences with independently verified outcomes."""

import hashlib
from pathlib import Path

from minisweagent.evolver.analysis import read
from minisweagent.evolver.schemas import EffectProfile, PairedResult
from minisweagent.evolver.trajectory import event_windows, parse


def _events(path: str | None, inherited: int) -> list[dict]:
    if not path or not Path(path).is_file():
        return []
    steps, _ = parse(read(Path(path)))
    return [
        dict(step=s["step_id"], commands=[c["command"][:900] for c in s["tool_calls"][:6]],
             returncodes=[o["returncode"] for o in s["observations"]],
             command_digests=[hashlib.sha256(c["command"].encode()).hexdigest() for c in s["tool_calls"]],
             writes=s["write_paths"][:20], message_index=s["message_index"],
             observations=[{"message_index": o["message_index"], "excerpt": o["text"][:600]}
                           for o in s["observations"][:3]],
             retries=[{"command": o["timeout_recovery"]["command"],
                       "attempts": [{k: v for k, v in attempt.items() if k != "elapsed_seconds"}
                                    for attempt in o["timeout_recovery"]["attempts"]]}
                      for o in s["observations"] if o.get("timeout_recovery")])
        for s in steps if s["model_call"] > inherited
    ]


def compare_trajectories(pair: PairedResult, local: dict, *, inherited: int = 0, store: Path | None = None) -> EffectProfile:
    h0, h1 = pair.baseline, pair.candidate
    left, right = _events(h0.trajectory, inherited), _events(h1.trajectory, inherited)
    divergence = None
    for i in range(max(len(left), len(right))):
        a = left[i] if i < len(left) else None
        b = right[i] if i < len(right) else None
        comparable = lambda event: {k: event[k] for k in ("command_digests", "returncodes", "retries")} if event else None
        if comparable(a) != comparable(b):
            divergence = {"baseline": a, "candidate": b}
            break
    windows = {}
    for side, label, events in (("baseline", "h0", left), ("candidate", "h1", right)):
        focus = [item["step"] for item in [((divergence or {}).get(side))] if item]
        if side == "candidate":
            focus = local.get("activation_step_ids", []) + focus + local.get("recurring_trigger_step_ids", [])
            focus += [x["step_id"] for x in local.get("evidence_refs", {}).get("successful_retests", [])]
        focus += [event["step"] for event in events if any(code not in (None, 0) for code in event["returncodes"])]
        focus += [event["step"] for event in events[-2:]]
        for event in event_windows(events, focus):
            windows[f"{label}:event-{event['step']}"] = event
        if divergence and divergence.get(side):
            event = divergence[side]
            divergence[side] = event | {"ref": f"{label}:event-{event['step']}"}
    valid = pair.validity == "VALID"
    before, after = h0.rewards or {}, h1.rewards or {}
    retest = "UNKNOWN"
    if valid and before.get("target_retest") in (0, 1) and after.get("target_retest") in (0, 1):
        retest = "IMPROVED" if after["target_retest"] > before["target_retest"] else (
            "WORSE" if after["target_retest"] < before["target_retest"] else "UNCHANGED")
    cost = {key: h1.metrics[key] - h0.metrics[key] for key in (
        "continuation_calls", "continuation_tokens", "continuation_cost", "task_seconds")
        if h0.metrics.get(key) is not None and h1.metrics.get(key) is not None and valid}
    file_changes = None
    if valid and store and h0.checkpoint_id and h1.checkpoint_id:
        from minisweagent.mini_checkpoint.repository import Repository
        repo = Repository(store)
        old, new = repo.environment(h0.checkpoint_id), repo.environment(h1.checkpoint_id)
        paths = old.keys() | new.keys()
        file_changes = sorted(path for path in paths if
                              {k: v for k, v in old.get(path, {}).items() if k != "ref"} !=
                              {k: v for k, v in new.get(path, {}).items() if k != "ref"})
    activated = bool(local.get("activation_step_ids") or local.get("source_message_indices"))
    if retest == "UNKNOWN" and valid:
        def retries(events: list[dict]) -> dict:
            return {entry["command"]: entry["attempts"][-1]["returncode"]
                    for event in events for entry in event["retries"] if entry["attempts"]}
        old_retries, new_retries = retries(left), retries(right)
        common = old_retries.keys() & new_retries.keys()
        if any(old_retries[command] != 0 and new_retries[command] == 0 for command in common):
            retest = "IMPROVED"
        elif any(old_retries[command] == 0 and new_retries[command] != 0 for command in common):
            retest = "WORSE"
    return EffectProfile(
        validity=pair.validity, activation=dict(
            applied=local.get("patch_applied"), loaded=local.get("activation_kind") == "candidate_runtime_loaded",
            hook="OBSERVED" if activated else "UNKNOWN", evidence=local.get("source_message_indices", [])),
        mechanism=dict(change=retest, candidate_observation=local.get("mechanism", "unknown"),
                       verifier_retests={"baseline": before.get("target_retest"), "candidate": after.get("target_retest")},
                       event_refs=[ref for ref, event in windows.items() if event["retries"]]),
        outcome=dict(baseline=before, candidate=after, reward_delta=after["reward"] - before["reward"] if valid else None,
                     cost_delta=cost),
        regression=dict(status={"passed": "NOT_FOUND", "detected": "DETECTED"}.get(local.get("regression"), "NOT_TESTED")
                        if local.get("regression") != "inconclusive" else "UNKNOWN"),
        evidence=dict(first_divergence=divergence, changed_paths=file_changes, evidence_index=windows,
                      file_evidence={path: [ref for ref, event in windows.items() if path in event["writes"]]
                                     for path in file_changes or []},
                      baseline_trajectory=h0.trajectory, candidate_trajectory=h1.trajectory,
                      baseline_evaluation_id=h0.evaluation_id, candidate_evaluation_id=h1.evaluation_id))
