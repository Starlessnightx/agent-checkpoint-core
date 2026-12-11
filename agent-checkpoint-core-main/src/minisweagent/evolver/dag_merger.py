"""Conservative three-way merges. Conflicts leave both branches intact."""

import subprocess
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from minisweagent.evolver.analysis import read
from minisweagent.evolver.harness_dag import HarnessDAG
from minisweagent.evolver.source_patch import PACKAGE


class MergeConflict(ValueError):
    pass


def case_costs(profile: dict, metric: str | None) -> dict[str, float]:
    costs = {}
    if metric:
        for case in profile["case_results"]:
            if case["validity"] != "VALID":
                continue
            value = case["effect"]["outcome"]["cost_delta"].get(metric)
            if value is not None:
                costs.setdefault(case["case"]["task_id"], []).append(value)
    return {key: mean(values) for key, values in costs.items()}


def mechanism_preserved(record: dict, index: int | str) -> bool:
    profile = record.get("effect", {})
    observations = record.get("mechanism_evidence", [])
    if isinstance(index, str):
        index = next((i for i, item in enumerate(observations) if item.get("descriptor_id") == index), len(observations))
    if index >= len(observations):
        return (index == 0 and not observations
                and profile.get("activation", {}).get("hook") == "OBSERVED"
                and profile.get("mechanism", {}).get("change") == "IMPROVED")
    target = observations[index]
    return (target["activated"] and not target["recurring"]
            and target["observation"] == "target_retest_passed"
            and (target["successful_retest"] or (
                sum(item["activated"] for item in observations) == 1
                and profile["mechanism"]["change"] == "IMPROVED")))


def retained_benefits(profile: dict, parents: list[dict], metric: str | None, *,
                      case_ids: dict[str, str] | None = None) -> tuple[set[str], bool]:
    reward_targets = {task for parent in parents for task, delta in parent["task_deltas"].items() if delta > 0}
    cost_targets = {task for parent in parents for task, delta in case_costs(parent, metric).items()
                    if delta < 0 and parent["task_deltas"].get(task, 0) >= 0}
    records = {record["case"]["case_id"]: record for record in profile.get("case_results", [])}
    mechanisms, controls = set(), set()
    supported = set()
    for index, parent in enumerate(parents):
        if any(delta > 0 for delta in parent["task_deltas"].values()) or any(
                delta < 0 and parent["task_deltas"].get(task, 0) >= 0
                for task, delta in case_costs(parent, metric).items()):
            supported.add(index)
        for record in parent.get("case_results", []):
            if record["validity"] != "VALID":
                continue
            case = record["case"]
            key = (case_ids or {}).get(case["case_id"], case["case_id"])
            if case["role"] == "control":
                controls.add(key)
            else:
                observations = record.get("mechanism_evidence", [])
                for position in range(len(observations) or 1):
                    if mechanism_preserved(record, position):
                        descriptor_id = observations[position].get("descriptor_id", index) if observations else index
                        mechanisms.add((key, descriptor_id, case["task_id"]))
                        supported.add(index)
    rewards, costs = profile["task_deltas"], case_costs(profile, metric)
    targets = reward_targets | cost_targets | {task for _, _, task in mechanisms}
    eligible = {key: record for key, record in records.items() if record["validity"] == "VALID"}
    clean = all(record["effect"].get("regression", {}).get("status") != "DETECTED"
                and record.get("reward_delta", 0) >= 0
                for record in eligible.values())
    if len(supported) != len(parents):
        return set(), False
    return targets, bool(targets and profile["validity"] == "VALID" and clean
                         and controls <= eligible.keys()
                         and all(rewards.get(task, 0) > 0 for task in reward_targets)
                         and all(costs.get(task, 0) < 0 for task in cost_targets)
                         and all(key in eligible and mechanism_preserved(eligible[key], index)
                                 for key, index, _ in mechanisms)
                         and not any(delta < 0 for delta in rewards.values()))


def merge_value(base, left, right):
    if left == right or right == base:
        return left
    if left == base:
        return right
    if all(isinstance(value, dict) for value in (base, left, right)):
        missing = object()
        result = {}
        for key in sorted(base.keys() | left.keys() | right.keys()):
            value = merge_value(base.get(key, missing), left.get(key, missing), right.get(key, missing))
            if value is not missing:
                result[key] = value
        return result
    raise MergeConflict("Three-way configuration conflict")


def merge(dag: HarnessDAG, left: str, right: str):
    ancestor = dag.common_ancestor(left, right)
    if ancestor is None:
        raise MergeConflict("No common Harness ancestor")
    base, a, b = (dag.versions[key] for key in (ancestor, left, right))
    roots = [Path(item.source_ref) / PACKAGE for item in (base, a, b)]
    with TemporaryDirectory(dir=dag.root) as directory:
        staging = Path(directory)
        for relative in sorted({file.relative_to(root) for root in roots for file in root.rglob("*") if file.is_file()}):
            inputs = [root / relative for root in roots]
            values = [file.read_bytes() if file.is_file() else None for file in inputs]
            common, one, two = values
            if one == two or two == common:
                result = one
            elif one == common:
                result = two
            elif all(value is not None for value in values):
                command = ["git", "merge-file", "-p", *[str(inputs[i]) for i in (1, 0, 2)]]
                merged = subprocess.run(command, capture_output=True, check=False, timeout=30)
                if merged.returncode:
                    raise MergeConflict(f"Conflicting source edits in {relative}")
                result = merged.stdout
            else:
                raise MergeConflict(f"Add/delete conflict in {relative}")
            if result is not None:
                target = staging / PACKAGE / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(result)
        config = merge_value(*(read(Path(item.config_ref)) for item in (base, a, b)))
        return dag.add(staging, config, parent=left, merged=[left, right], kind="merge", worker=a.worker or b.worker,
                       patches=list(dict.fromkeys(a.patch_ids + b.patch_ids)))
