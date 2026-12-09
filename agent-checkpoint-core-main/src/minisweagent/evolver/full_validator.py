"""Run a fixed full-task suite for both Harness versions."""

from pathlib import Path
from statistics import mean, pstdev

from minisweagent.evolver.analysis import read, save
from minisweagent.evolver.paired_runner import run_pair
from minisweagent.evolver.source_patch import SourcePatch, configured_launcher
from minisweagent.evolver.schemas import EvaluationCase, FullEvaluation, PairedResult


def summarize(pairs: list[PairedResult]) -> FullEvaluation:
    by_task: dict[str, list[float]] = {}
    costs: dict[str, list[float]] = {}
    complete = bool(pairs) and all(pair.validity == "VALID" for pair in pairs)
    for pair in pairs:
        if pair.validity != "VALID":
            continue
        before, after = pair.baseline, pair.candidate
        by_task.setdefault(pair.case.task_id, []).append(after.rewards["reward"] - before.rewards["reward"])
        for key in ("continuation_calls", "continuation_tokens", "continuation_cost", "task_seconds"):
            if before.metrics.get(key) is not None and after.metrics.get(key) is not None:
                costs.setdefault(key, []).append(after.metrics[key] - before.metrics[key])
    delta = {task: mean(values) for task, values in by_task.items()}
    return FullEvaluation(
        validity="VALID" if complete else "INCONCLUSIVE", pairs=pairs,
        reward_delta=mean(delta.values()) if complete else None,
        release_gate="ACCEPT" if complete and any(value > 0 for value in delta.values())
        and not any(value < 0 for value in delta.values()) else "HOLD",
        reward_delta_sd=pstdev(delta.values()) if complete else None,
        gains=sorted(task for task, value in delta.items() if value > 0),
        regressions=sorted(task for task, value in delta.items() if value < 0),
        cost_delta={key: mean(value) for key, value in costs.items()},
    )


def validate(manifest: Path, output: Path, repeats: int = 1) -> FullEvaluation:
    from minisweagent.mini_checkpoint.harbor_runner import directory_digest

    entries = read(manifest)
    if not entries or repeats < 1:
        raise ValueError("Full evaluation needs tasks and a positive repeat count")
    task_ids = [item["task_id"] for item in entries]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Task IDs must be unique in the suite")
    output.mkdir(parents=True, exist_ok=False)
    launcher = configured_launcher()
    pairs = []
    for i, entry in enumerate(entries, 1):
        task = (manifest.parent / entry["task"]).resolve()
        store = (manifest.parent / entry["store"]).resolve()
        task_digest = directory_digest(task, ("instruction.md", "task.toml", "environment", "tests"))
        versions = {}
        sources = []
        for side in ("baseline", "candidate"):
            config = (manifest.parent / entry[side]["config"]).resolve()
            versions[side] = {"config": config}
            if record := entry[side].get("version_record"):
                info = read((manifest.parent / record).resolve())
                if info["version_id"] != entry[side]["version"] or not info.get("source") or not info.get("source_patch", True) or not launcher:
                    raise ValueError("Source suite needs a matching version record and an isolation launcher")
                source = SourcePatch(Path(info["source"]), launcher, [], info["patch_id"], info["source_hash"])
                source.verify_tree()
                sources.append(source)
                versions[side].update(source.options)
        case = EvaluationCase(task_id=entry["task_id"], task_digest=task_digest, checkpoint_id=None,
                              baseline_version=entry["baseline"]["version"], candidate_version=entry["candidate"]["version"],
                              restore_mode="fresh")
        for trial in range(1, repeats + 1):
            pair = run_pair(case, task=task, store=store, output=output / f"task-{i:03}-repeat-{trial:03}",
                            baseline=versions["baseline"], candidate=versions["candidate"])
            for source in sources:
                source.verify_tree()
            pairs.append(pair)
            save(output / "full-evaluation.json", summarize(pairs).model_dump(mode="json"))
    return summarize(pairs)
