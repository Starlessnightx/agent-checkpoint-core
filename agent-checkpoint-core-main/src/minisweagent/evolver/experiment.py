"""Run repeated, comparable Reflector feedback experiments."""

import csv
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

import yaml

from minisweagent.evolver.analysis import read, save
from minisweagent.evolver.workflow import model_endpoint, run_round


def _reward(result: dict) -> float | None:
    full = result.get("full_validation") or {}
    if full.get("status") == "completed":
        return (full.get("score", {}).get("rewards") or {}).get("reward")
    return None


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _report(rows: list[dict], seed: int) -> dict:
    rng = random.Random(seed)
    grouped = {}
    totals = {}
    for row in rows:
        totals.setdefault(row["mode"], []).append(row)
        if row["revision_gain"] is not None:
            grouped.setdefault(row["mode"], {}).setdefault(row["task"], []).append(row["revision_gain"])
    def interval(values: list[float]) -> list[float] | None:
        if len(values) < 2:
            return None
        draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
        return [draws[50], draws[1949]]

    report = {}
    for mode, groups in grouped.items():
        values = [mean(items) for items in groups.values()]
        report[mode] = dict(tasks=len(values), mean_revision_gain=mean(values), bootstrap_interval=interval(values))
    for mode, runs in totals.items():
        entry = report.setdefault(mode, {})
        entry["runs"] = len(runs)
        entry["revision_success_rate"] = sum((r["revision_gain"] or 0) > 0 for r in runs) / len(runs)
        entry["regression_rate"] = sum((r["revision_gain"] or 0) < 0 for r in runs) / len(runs)
        complete = [r["evaluation_cost"] for r in runs]
        entry["evaluation_cost"] = {k: sum(x[k] for x in complete)
                                    for k in set.intersection(*(set(x) for x in complete))}
    contrasts = {}
    structured = grouped.get("paired_structured", {})
    for mode in sorted(grouped.keys() - {"paired_structured"}):
        other = grouped[mode]
        changes = [mean(structured[task]) - mean(other[task]) for task in sorted(structured.keys() & other.keys())]
        if changes:
            contrasts[mode] = dict(tasks=len(changes), mean_gain_difference=mean(changes),
                                   paired_bootstrap_interval=interval(changes))
    return {"schema_version": 1, "runs": len(rows), "by_mode": report, "structured_contrasts": contrasts}


def run_experiment(config: Path, output: Path) -> dict:
    spec = yaml.safe_load(config.read_text())
    case_manifest = (config.parent / spec["tasks_manifest"]).resolve()
    cases = read(case_manifest)
    modes = spec.get("feedback_modes", ["full_trajectory", "paired_raw", "paired_structured"])
    repeats, max_rounds = spec.get("repeats", 1), spec.get("max_rounds", 2)
    if not cases or not modes or repeats < 1 or max_rounds < 2 or len(set(modes)) != len(modes):
        raise ValueError("Experiment needs cases, distinct feedback modes, repetitions and at least two rounds")
    endpoint = model_endpoint()
    proposal_hashes = {
        case["proposal"]: hashlib.sha256((case_manifest.parent / case["proposal"]).read_bytes()).hexdigest()
        for case in cases
    }
    seed = spec.get("seed", 0)
    tasks = [(case, mode, repeat) for case in cases for mode in modes for repeat in range(1, repeats + 1)]
    random.Random(seed).shuffle(tasks)
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_bytes(config.read_bytes())
    save(output / "task_manifest.json", cases)
    save(output / "protocol.json", {"schema_version": 1, "seed": seed, "endpoint": endpoint,
                                     "task_manifest_sha256": hashlib.sha256(case_manifest.read_bytes()).hexdigest(),
                                     "initial_patch_sha256": proposal_hashes})
    rows = []
    for index, (case, mode, repeat) in enumerate(tasks, 1):
        if model_endpoint() != endpoint:
            raise ValueError("Experiment requires a frozen Evolver endpoint")
        paths = {key: (case_manifest.parent / case[key]).resolve()
                 for key in ("analysis", "trajectory", "task", "store", "full_config")}
        parent = output / f"trial-{index:04}"
        proposal = (case_manifest.parent / case["proposal"]).resolve()
        if hashlib.sha256(proposal.read_bytes()).hexdigest() != proposal_hashes[case["proposal"]]:
            raise ValueError("Initial proposal changed during the experiment")
        previous = None
        results = []
        for number in range(1, max_rounds + 1):
            directory = parent / f"round-{number:03}"
            result = run_round(**paths, source_checkpoint=case["source_checkpoint"], output=directory,
                               proposal=proposal if number == 1 else None, previous=previous, paired=True,
                               feedback_mode=mode, reflect_with_model=True, frozen_endpoint=endpoint,
                               force_full_evaluation=True, full_feedback_repeats=spec.get("full_feedback_repeats", 2),
                               selector=spec.get("selector", "patch_aware"), selector_seed=seed + repeat,
                               case_bank=(config.parent / spec["case_bank"]).resolve() if spec.get("case_bank") else None)
            previous = directory / "round-result.json"
            results.append(result)
            _append(output / "revisions.jsonl", dict(mode=mode, repeat=repeat, task=case["task_id"],
                                                      record=str(previous), decision=result.get("review", {}).get("decision")))
            if result.get("review", {}).get("decision") != "REVISE":
                break
        first, final = _reward(results[0]), _reward(results[-1])
        gain = final - first if len(results) > 1 and first is not None and final is not None else None
        from minisweagent.mini_checkpoint.repository import Repository

        repository = Repository(paths["store"])
        ids = {read(path).get("run_id") for path in parent.rglob("checkpoint-evaluation.json")}
        metrics = [repository.get_run(run_id)["metrics"] for run_id in ids if run_id]
        costs = {key: sum(m[key] for m in metrics) for key in (
            "continuation_calls", "continuation_tokens", "continuation_cost", "task_seconds"
        ) if metrics and all(m.get(key) is not None for m in metrics)}
        row = dict(task=case["task_id"], mode=mode, repeat=repeat, rounds=len(results),
                   before=first, after=final, revision_gain=gain, accepted=results[-1]["accepted"],
                   directory=str(parent), evaluation_cost=costs)
        rows.append(row)
        _append(output / "trials.jsonl", row)
        save(output / "summary.json", _report(rows, seed))
    with (output / "analysis.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return _report(rows, seed)


def run_search_study(config: Path, output: Path) -> dict:
    """Run the same fixed protocol under the five search ablation conditions."""
    from minisweagent.evolver.search_controller import SearchController
    from minisweagent.mini_checkpoint.storage import locked

    config = config.resolve()
    spec = yaml.safe_load(config.read_text())
    spec["task_manifest"] = str((config.parent / spec["task_manifest"]).resolve())
    spec["initial_harness"] = {key: str((config.parent / spec["initial_harness"][key]).resolve())
                               for key in ("source", "config")}
    variants = {
        "full_only": {"research": {"mode": "full_only"}},
        "checkpoint_guided": {},
        "no_grouping": {"discovery": {"grouping": False}},
        "no_merge": {"dag": {"merge": False}},
        "rule_anchor": {"discovery": {"llm_anchors": False}},
    }
    output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for name, overrides in variants.items():
        settings = spec | {key: spec.get(key, {}) | values for key, values in overrides.items()}
        target = output / name
        path = output / f"{name}.json"
        if path.exists() and read(path) != settings:
            raise ValueError("Study configuration changed between runs")
        save(path, settings)
        with locked(target):
            resume = (target / "search-protocol.json").is_file()
            result = SearchController(target, None if resume else path).run()
        summaries[name] = {"holdout": result["holdout"], "metrics": result["metrics"], "wall_time": result["wall_time"]}
        save(output / "study-summary.json", summaries)
    return summaries
