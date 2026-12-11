"""Turn verified Evolver rounds into reproducible conversational SFT datasets."""

import hashlib
import json
from pathlib import Path

from minisweagent.evolver.analysis import read, save


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accepted(record: dict) -> bool:
    validation = record.get("full_validation") or {}
    rewards = (validation.get("score") or {}).get("rewards") or {}
    effect = record.get("effect", {})
    return (record["accepted"] is True and record["review"]["decision"] == "KEEP"
            and effect["validity"] == "completed" and effect["activation"] == "observed"
            and not effect["recurring_trigger_step_ids"] and (effect["rewards"] or {}).get("reward") == 1
            and effect.get("mechanism") not in {"target_retest_failed", "conflicting_target_evidence"}
            and effect.get("regression") not in {"detected", "inconclusive"}
            and effect.get("transfer") != "inconclusive_or_failed"
            and effect.get("source_evidence") != "missing"
            and validation.get("status") == "completed" and rewards.get("reward") == 1
            and bool(validation.get("evaluation_id")) and bool(effect.get("evaluation_id")))


def export(root: Path, splits: Path, output: Path) -> dict:
    """Export recorded role interactions and independent outcomes without creating labels."""
    groups = read(splits)
    if not isinstance(groups, dict) or set(groups.values()) - {"train", "dev", "holdout"}:
        raise ValueError("Splits must map task groups to train, dev, or holdout")
    rows = {"interactions": [], "outcomes": []}
    digests = {}
    for path in sorted(root.rglob("round-result.json")):
        result = read(path)
        case = result.get("case", {})
        group = case.get("task_group")
        audit = path.parent / "role-interactions.json"
        if not audit.is_file() or group not in groups:
            continue
        split = groups[group]
        task_digest = case.get("task_digest")
        if task_digest and digests.setdefault(task_digest, split) != split:
            raise ValueError("Identical task definitions occupy different splits")
        identity = {"round_sha256": sha(path), "task_group": group, "split": split}
        rows["interactions"].extend(identity | call for call in read(audit))
        rows["outcomes"].append(identity | {
            "status": result.get("status", "evaluated"), "accepted": result.get("accepted"),
            "full_validation": result.get("full_validation"), "comparison": result.get("comparison"),
            "effect": result.get("effect"), "review": result.get("review"),
        })
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, records in rows.items():
        file = output / f"{name}.jsonl"
        file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
        files[name] = {"rows": len(records), "sha256": sha(file)}
    manifest = {"schema_version": 1, "groups": groups, "files": files}
    save(output / "interaction-dataset.json", manifest)
    return manifest


def export_feedback(root: Path, splits: Path, output: Path) -> dict:
    """Export auditable execution, diagnosis, and verified revision records."""
    from minisweagent.evolver.schemas import FullEvaluation, PairedResult

    assignments = read(splits)
    rounds = {sha(path): (path, read(path)) for path in sorted(root.rglob("round-result.json"))}
    output.mkdir(parents=True, exist_ok=False)
    layers = {"d1": [], "d2": [], "d3": []}
    task_splits = {}
    for key, (path, result) in rounds.items():
        case = result.get("case", {})
        group = case.get("task_group")
        if group not in assignments:
            continue
        split = assignments[group]
        if split not in {"train", "dev", "holdout"}:
            raise ValueError("Unsupported task split")
        digest = case.get("task_digest")
        if digest and task_splits.setdefault(digest, split) != split:
            raise ValueError("Identical task content occurs in multiple splits")
        pair_path, effect_path, full_path = (
            path.parent / name for name in ("paired-result.json", "effect-profile.json", "full-evaluation.json")
        )
        if not pair_path.is_file() or not effect_path.is_file():
            continue
        pair = PairedResult.model_validate(read(pair_path))
        shared = dict(round_sha256=key, task_group=group, split=split)
        layers["d1"].append(shared | {"case": case, "patch": result["patch"], "pair": pair.model_dump(mode="json")})
        layers["d2"].append(shared | {"diagnosis": read(effect_path)})
        prior = rounds.get(result.get("previous_sha256"))
        if split == "holdout" or not prior or pair.validity != "VALID" or not full_path.is_file():
            continue
        prior_path, earlier = prior
        prior_full_path = prior_path.parent / "full-evaluation.json"
        if not prior_full_path.is_file() or not earlier.get("training"):
            continue
        first = FullEvaluation.model_validate(read(prior_full_path))
        last = FullEvaluation.model_validate(read(full_path))
        if first.validity != "VALID" or last.validity != "VALID":
            continue
        if earlier["case"]["checkpoint"]["checkpoint_id"] != case["checkpoint"]["checkpoint_id"]:
            continue
        review = earlier["review"].get("model_review", {})
        if review.get("decision") != "REVISE" or not review.get("revision_instruction"):
            continue
        before, after = first.reward_delta, last.reward_delta
        if before is None or after is None:
            continue
        gain = after if (result.get("comparison") or {}).get("evaluation_baseline_id") else after - before
        interaction_file = prior_path.parent / "role-interactions.json"
        if not interaction_file.is_file():
            continue
        reflection = next((call for call in reversed(read(interaction_file))
                           if call["role"] == "reflector" and call.get("parsed_response")), None)
        if not reflection:
            continue
        layers["d3"].append(shared | {"reflection_call": reflection, "implemented_patch": result["training"]["proposal"],
                                      "global_revision_gain": gain})
    files = {}
    for name, rows in layers.items():
        path = output / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        files[name] = dict(rows=len(rows), sha256=sha(path))
    manifest = {"schema_version": 1, "files": files, "groups": assignments}
    save(output / "feedback-dataset.json", manifest)
    return manifest
