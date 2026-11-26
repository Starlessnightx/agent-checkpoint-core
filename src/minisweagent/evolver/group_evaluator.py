"""Evaluate frozen source/config versions with the existing Harbor protocol."""

from pathlib import Path
from statistics import mean

from minisweagent.evolver.analysis import read, save
from minisweagent.evolver.candidate_repair import search_launcher
from minisweagent.evolver.case_runner import recover_evaluation, replay_intervention, run_case
from minisweagent.evolver.effect_analyzer import compare_trajectories
from minisweagent.evolver.harness_dag import identity
from minisweagent.evolver.schemas import CheckpointCase, EvaluationCase, GroupEvaluation
from minisweagent.evolver.source_patch import SourcePatch
from minisweagent.evolver.workflow import effect


def executor_protocol(path: Path) -> dict:
    from minisweagent.agents.default import AgentConfig
    from minisweagent.mini_checkpoint.cli import make_model

    settings = read(path)
    model = dict(settings["model"])
    kind = model.pop("model_class", None)
    effective = make_model(model, kind)
    params = effective.config.model_dump(mode="json")
    params.pop("observation_template", None)
    agent = AgentConfig(**settings.get("agent", {}))
    return {"executor": type(effective).__name__, "config": params,
            "budget": [agent.step_limit, agent.cost_limit, agent.wall_time_limit_seconds,
                       agent.max_consecutive_format_errors]}


class SearchEvaluator:
    def __init__(self, root: Path):
        self.root = root

    def _source(self, version):
        if not version.worker:
            return None
        launcher = search_launcher()
        if not launcher:
            raise ValueError("The candidate needs the configured isolated source launcher")
        return SourcePatch(Path(version.source_ref), launcher, [], version.source_hash, version.source_hash)

    def rollout(self, version, case: CheckpointCase, attempt: str, checkpoint: str | None = None) -> dict:
        import yaml

        from minisweagent.mini_checkpoint.agent_adapter import revision
        from minisweagent.mini_checkpoint.harbor_runner import directory_digest
        from minisweagent.mini_checkpoint.repository import Repository
        from minisweagent.mini_checkpoint.tree_cli import configured, make_model

        task, store = Path(case.task_path), Path(case.store_path)
        if directory_digest(task, ("instruction.md", "task.toml", "environment", "tests")) != case.task_digest:
            raise ValueError("Search task definition changed")
        key = identity([version.version_id, case.task_id, case.task_digest, case.verifier_digest, checkpoint, attempt, revision()])
        path = self.root / "trials" / f"trial-{key[:24]}"
        report_path = path / "checkpoint-evaluation.json"
        if report_path.is_file():
            report = read(report_path)
            if report["score"]["task_digest"] != case.task_digest or report["verifier_digest"] != case.verifier_digest:
                raise ValueError("Cached run does not match requested evaluation")
            if report["status"] == "completed" and not Path(report.get("trajectory") or "").is_file():
                raise ValueError("Cached run is missing its trajectory evidence")
            return report | {"version_id": version.version_id}
        if path.exists():
            # Preserve an interrupted run; a partial trial is not a cache entry.
            index = 1
            while path.with_name(f"{path.name}-partial-{index}").exists():
                index += 1
            path.rename(path.with_name(f"{path.name}-partial-{index}"))
        config = Path(version.config_ref)
        source = self._source(version)
        intervention = None
        if checkpoint:
            repo = Repository(store)
            node = repo.get_checkpoint(checkpoint)
            if not node["can_continue_recorded_dependencies"] or node["resume_phase"] != "next_query":
                raise ValueError("Checkpoint is unavailable for exact replay")
            state = repo.load_agent(checkpoint)
            settings = yaml.safe_load(config.read_text())
            model_values = dict(settings["model"])
            kind = model_values.pop("model_class", state["model_state"]["type"])
            model = make_model(model_values, kind)
            agent = state["config"]["agent"] | settings.get("agent", {})
            environment = state["config"]["environment"] | settings.get("environment", {}) | {
                "image": repo.base(node["base_id"])["contract"]["image_id"]
            }
            effective = configured(model, agent, environment)
            runtime = source.revision() if source else revision()
            _, intervention = replay_intervention(repo, node, state, effective, runtime, "Search exact paired variation")
            config = self.root / "replay-configs" / f"{key}.json"
            save(config, settings | {"environment": {name: value for name, value in settings.get("environment", {}).items()
                                                     if name != "image"}})
        report = run_case(task=task, store=store, output=path, config=config, checkpoint=checkpoint,
                          intervention=intervention, source=source)
        return report | {"version_id": version.version_id}

    def pair(self, parent, candidate, case: CheckpointCase, slot: str, *, fresh: bool,
             allow_fresh: bool = True) -> tuple:
        if executor_protocol(Path(parent.config_ref)) != executor_protocol(Path(candidate.config_ref)):
            raise ValueError("Search pair changed Executor configuration or budget")
        checkpoints = [] if fresh else [key for key in [case.source_checkpoint_id, *case.alternatives] if key]
        checkpoints += [None] if fresh or allow_fresh or not case.source_checkpoint_id else []
        history = []
        pair = None
        for index, checkpoint in enumerate(checkpoints):
            protocol = EvaluationCase(task_id=case.task_id, task_digest=case.task_digest, checkpoint_id=checkpoint,
                                      baseline_version=parent.version_id, candidate_version=candidate.version_id,
                                      restore_mode="exact" if checkpoint else "fresh")
            try:
                left = self.rollout(parent, case, f"{slot}:{index}:h0", checkpoint)
                right = self.rollout(candidate, case, f"{slot}:{index}:h1", checkpoint)
                pair = recover_evaluation(protocol, left, right, Path(case.store_path))
                kind = None
                if pair.validity != "VALID":
                    incompatible = checkpoint and (not pair.checks["same_restore_mode"] or not pair.checks["same_source"])
                    kind = "CHECKPOINT_INCOMPATIBLE" if incompatible else "INVALID_PAIRED_EVALUATION"
                history.append({"checkpoint": checkpoint, "validity": pair.validity, "checks": pair.checks,
                                "failure_kind": kind,
                                "baseline_evaluation_id": left.get("evaluation_id"),
                                "candidate_evaluation_id": right.get("evaluation_id")})
                if pair.validity == "VALID":
                    return pair, right, history
            except (ValueError, KeyError, OSError) as exc:
                history.append({"checkpoint": checkpoint, "validity": "INVALID", "reason": str(exc)[:1000],
                                "failure_kind": "CHECKPOINT_INCOMPATIBLE" if checkpoint else "INVALID_PAIRED_EVALUATION",
                                "error_type": type(exc).__name__})
        return pair, None, history


def requires_fresh(case, descriptor, impact, explicit: bool) -> bool:
    if explicit or case.restore_mode != "exact" or impact.get("affects_prefix") or impact.get("state_contract_changed"):
        return True
    if descriptor["hook"] != "source_patch" and not descriptor.get("target_behaviors"):
        return False
    # A source patch without a grounded target has no justified exact boundary.
    targets = descriptor.get("target_behaviors", [])
    if not targets or not case.trajectory_path:
        return True
    from minisweagent.evolver.trajectory import parse
    steps, _ = parse(read(Path(case.trajectory_path)))
    hits = [step["model_call"] for step in steps if any(
        ("command" not in behavior or any(c["command"] == behavior["command"] for c in step["tool_calls"])) and
        ("output_contains" not in behavior or any(behavior["output_contains"] in o["text"] for o in step["observations"]))
        for behavior in targets)]
    return not hits or case.model_call >= min(hits)


def run_group(evaluator: SearchEvaluator, parent, candidate, group, descriptor: dict, impact: dict,
              directory: Path, *, minimum: int, coverage: float, fresh: bool, allow_fresh: bool) -> GroupEvaluation:
    cases = []
    evidence = {}
    by_task = {}
    cost = {}
    valid_ids, invalid_ids, activated = [], [], []
    for case in group.cases:
        forced = requires_fresh(case, descriptor, impact, fresh)
        if forced and not (fresh or allow_fresh):
            pair, report, attempts = None, None, [{"validity": "INVALID", "reason": "No compatible exact boundary"}]
        else:
            pair, report, attempts = evaluator.pair(parent, candidate, case,
                f"group:{group.group_id}:{candidate.version_id}:{case.case_id}", fresh=forced, allow_fresh=allow_fresh)
        record = dict(case=case.model_dump(mode="json"), attempts=attempts, validity="INVALID")
        if pair:
            record["pair"] = pair.model_dump(mode="json")
        if pair and pair.validity == "VALID":
            valid_ids.append(case.case_id)
            raw = read(Path(pair.candidate.trajectory))
            inherited = 0
            if pair.case.checkpoint_id:
                from minisweagent.mini_checkpoint.repository import Repository
                inherited = Repository(Path(case.store_path)).get_checkpoint(pair.case.checkpoint_id)["model_call_count"]
            descriptors = descriptor.get("constituents") or [descriptor]
            observations = [effect(report, raw,
                                   item | {"patch_sha256": candidate.source_hash}
                                   if descriptor.get("constituents") and item["hook"] == "source_patch" else item,
                                   inherited) for item in descriptors]
            local = observations[0]
            if len(observations) > 1:
                local = local | {
                    "activation": "observed" if any(item["activation"] == "observed" for item in observations) else "unobserved",
                    "activation_step_ids": sorted({step for item in observations for step in item["activation_step_ids"]}),
                    "constituent_effects": observations,
                }
            if local["activation"] == "observed":
                activated.append(case.case_id)
            profile = compare_trajectories(pair, local, inherited=inherited,
                                           store=Path(case.store_path)).model_dump(mode="json")
            record["mechanism_evidence"] = [
                {"descriptor_id": identity(hook), "activated": item["activation"] == "observed", "observation": item["mechanism"],
                 "successful_retest": bool(item["evidence_refs"]["successful_retests"]),
                 "recurring": bool(item["recurring_trigger_step_ids"]),
                 "regression": item["regression"]}
                for hook, item in zip(descriptors, observations)
            ]
            delta = profile["outcome"]["reward_delta"]
            record.update(validity="VALID", effect=profile, reward_delta=delta)
            by_task.setdefault(case.task_id, []).append(delta)
            for key, value in profile["outcome"]["cost_delta"].items():
                cost.setdefault(key, []).append(value)
            for ref, event in profile["evidence"]["evidence_index"].items():
                evidence[f"{group.group_id}/{case.case_id}/{ref}"] = event
            evidence[f"{group.group_id}/{case.case_id}/verifier"] = profile["outcome"]
        else:
            invalid_ids.append(case.case_id)
        cases.append(record)
        save(directory / f"case-{case.case_id}.json", record)
    fraction = len(valid_ids) / max(len(cases), 1)
    effects_by_role = {role: [case["case"]["case_id"] for case in cases
                             if case["validity"] == "VALID" and case["case"]["role"] == role]
                       for role in ("target", "transfer", "control")}
    check = len(by_task) >= minimum and bool(effects_by_role["target"]) and fraction >= coverage and bool(evidence)
    return GroupEvaluation(parent_version_id=parent.version_id, candidate_version_id=candidate.version_id,
                           group_id=group.group_id, case_results=cases, valid_case_ids=valid_ids,
                           invalid_case_ids=invalid_ids, activated_case_ids=activated,
                           task_deltas={key: mean(values) for key, values in by_task.items()},
                           cost_deltas={key: mean(values) for key, values in cost.items()}, evidence_index=evidence,
                           comparability_summary={"distinct_valid_tasks": len(by_task), "valid_fraction": fraction,
                                                  "valid_cases_by_role": effects_by_role},
                           validity="VALID" if check else "INCONCLUSIVE")
