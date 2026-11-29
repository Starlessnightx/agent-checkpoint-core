"""Persistent multi-task Harness search over the existing checkpoint/Harbor backend."""

import json
import math
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from minisweagent.evolver.analysis import read, save
from minisweagent.evolver.anchor_discovery import discover, trajectory_evidence
from minisweagent.evolver.anchor_grouping import build_job, group_anchors
from minisweagent.evolver.candidate_repair import prepare_candidate, search_launcher, validate
from minisweagent.agents.default import AgentConfig
from minisweagent.environments.docker import DockerEnvironmentConfig
from minisweagent.evolver.dag_merger import MergeConflict, merge, retained_benefits
from minisweagent.evolver.full_epoch import refresh, validate_suite
from minisweagent.evolver.group_evaluator import SearchEvaluator, run_group
from minisweagent.evolver.harness_dag import HarnessDAG, identity
from minisweagent.evolver.prompts import PROPOSE_A, PROPOSE_B, REFLECT
from minisweagent.evolver.schemas import CheckpointGroup, FailureRecord, GroupEvaluation, ProposalJob, Reflection, SearchState, Proposal
from minisweagent.evolver.search_model import ModelBudget, SearchModel, redact
from minisweagent.evolver.source_patch import fingerprint, read_sources, source_context
from minisweagent.evolver.workflow import ModelTransportError, model_endpoint, validated_endpoint


class SearchController:
    def __init__(self, output: Path, config: Path | None = None):
        from minisweagent.mini_checkpoint.agent_adapter import revision
        from minisweagent.mini_checkpoint.harbor_runner import directory_digest
        from minisweagent.mini_checkpoint.repository import Repository

        self.output = output.resolve()
        self.dag = HarnessDAG(self.output)
        protocol = self.output / "search-protocol.json"
        runtime_hash = fingerprint(None)
        if config:
            if protocol.exists():
                raise FileExistsError("Use search-resume for an existing search")
            endpoint = model_endpoint()
            self.output.mkdir(parents=True, exist_ok=True)
            config = config.resolve()
            spec = yaml.safe_load(config.read_text())
            if redact(spec) != spec:
                raise ValueError("Supply credentials through environment variables")
            manifest = (config.parent / spec["task_manifest"]).resolve()
            raw = yaml.safe_load(manifest.read_text())
            tasks = {}
            seen = set()
            for split in ("exploration", "validation", "holdout"):
                tasks[split] = []
                for entry in raw[split]:
                    path = (manifest.parent / entry["task"]).resolve()
                    task_id = entry["task_id"]
                    if not isinstance(task_id, str) or not task_id or any(t["task_id"] == task_id for t in sum(tasks.values(), [])):
                        raise ValueError("Task IDs must be unique across splits")
                    digest = directory_digest(path, ("instruction.md", "task.toml", "environment", "tests"))
                    if digest in seen:
                        raise ValueError("Identical task definitions cannot occupy multiple positions")
                    seen.add(digest)
                    tasks[split].append(dict(task_id=task_id, task_path=str(path),
                                            store_path=str(self.output / "stores" / identity(task_id)),
                                            task_digest=digest,
                                            verifier_digest=directory_digest(path, ("task.toml", "tests"))))
            if any(not tasks[split] for split in tasks):
                raise ValueError("Exploration, validation and holdout must be nonempty and disjoint")
            source = (config.parent / spec["initial_harness"]["source"]).resolve()
            settings = yaml.safe_load((config.parent / spec["initial_harness"]["config"]).read_text())
            for section, options in {
                "discovery": ("stage_max_steps", "max_anchors_per_task", "max_groups_per_epoch", "max_tasks_per_group", "min_distinct_tasks"),
                "checkpoint": ("max_cases_per_group", "min_valid_cases", "max_restore_attempts"),
                "evolver": ("max_model_calls",),
                "full_epoch": ("every_evolution_rounds", "validation_repeats", "max_candidates_to_validate"),
                "evolution": ("max_proposals_per_epoch",),
            }.items():
                for option in options:
                    value = spec.get(section, {}).get(option, 1)
                    if type(value) is not int or value < 1:
                        raise ValueError(f"{section}.{option} must be a positive integer")
            evolver = spec.get("evolver", {})
            timeout = evolver.get("request_timeout_seconds", 120)
            retries = evolver.get("max_model_retries", 3)
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("evolver.request_timeout_seconds must be finite and positive")
            if type(retries) is not int or retries < 0:
                raise ValueError("evolver.max_model_retries must be a nonnegative integer")
            if redact(settings) != settings:
                raise ValueError("Supply runtime credentials outside the archived Harness configuration")
            Repository(self.output / "validation-store")._safe(settings)
            root = self.dag.add(source, settings)
            root.worker = root.source_hash != runtime_hash
            if root.worker and not search_launcher():
                raise ValueError("External Harness source requires an isolated launcher")
            root.status = "ACCEPTED"
            self.dag.flush()
            state = SearchState(best_harness_id=root.version_id, active_version_ids=[root.version_id])
            save(self.output / "search-state.json", state.model_dump(mode="json"))
            save(protocol, dict(schema_version=1, spec=spec, tasks=tasks, endpoint=endpoint, runtime=revision(),
                                search_runtime=runtime_hash, initial_version=root.version_id, started_at=time.time(),
                                endpoint_policy={"mode": "openai_compatible_api",
                                                 "configured_revision": endpoint.get("revision"),
                                                 "exact_weights_verified": False,
                                                 "weight_version_limit": "The provider may update weights behind the same model identifier."}))
        self.protocol = read(protocol)
        endpoint = validated_endpoint(self.protocol["endpoint"])
        if "MINI_EVOLVER_MODEL" in os.environ or "MINI_EVOLVER_BASE_URL" in os.environ:
            if model_endpoint() != endpoint:
                raise ValueError("Frozen Evolver endpoint changed")
        elif "MINI_EVOLVER_MODEL_REVISION" in os.environ and os.environ["MINI_EVOLVER_MODEL_REVISION"] != endpoint.get("revision"):
            raise ValueError("Frozen Evolver model revision changed")
        if self.protocol["schema_version"] != 1 or self.protocol["runtime"] != revision():
            raise ValueError("Search protocol or runtime changed")
        if self.protocol.get("search_runtime", runtime_hash) != runtime_hash:
            raise ValueError("Search implementation changed since the run started")
        self.spec, self.tasks = self.protocol["spec"], self.protocol["tasks"]
        for task in sum(self.tasks.values(), []):
            path = Path(task["task_path"])
            if (directory_digest(path, ("instruction.md", "task.toml", "environment", "tests")) != task["task_digest"]
                or directory_digest(path, ("task.toml", "tests")) != task["verifier_digest"]):
                raise ValueError("A fixed task or verifier changed")
        self.dag.verify()
        self.state = SearchState.model_validate(read(self.output / "search-state.json"))
        self.evaluator = SearchEvaluator(self.output)
        settings = self.spec.get("evolver", {})
        self.model = SearchModel(self.output / "role-interactions", endpoint, settings.get("max_model_retries", 3),
                                 settings.get("max_model_calls", 300), settings.get("request_timeout_seconds", 120))

    def persist(self) -> None:
        self.state.model_calls_used, self.state.model_tokens_used = self.model.usage()
        self.state.active_version_ids = [key for key, node in self.dag.versions.items() if node.active]
        tokens = seconds = count = 0
        from minisweagent.mini_checkpoint.repository import Repository
        stores = {task["task_digest"]: task["store_path"] for task in sum(self.tasks.values(), [])}
        visited = set()
        for path in (self.output / "trials").glob("*/checkpoint-evaluation.json"):
            run = read(path)
            count += run.get("resume_mode") == "fresh"
            key = run.get("run_id")
            if not key or key in visited:
                continue
            visited.add(key)
            metrics = Repository(Path(stores[run["score"]["task_digest"]])).get_run(key)["metrics"] or {}
            tokens += metrics.get("continuation_tokens") or 0
            seconds += metrics.get("task_seconds") or 0
        self.state.executor_tokens_used, self.state.task_seconds_used, self.state.full_rollout_count = tokens, seconds, count
        save(self.output / "search-state.json", self.state.model_dump(mode="json"))

    def event(self, key: str, event_type: str, **data) -> None:
        path = self.output / "search-events.jsonl"
        history = path.read_text() if path.is_file() else ""
        if any(json.loads(line)["event_id"] == key for line in history.splitlines() if line):
            return
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            stream.write(history)
            stream.write(json.dumps(redact(dict(event_id=key, type=event_type, **data)), ensure_ascii=False) + "\n")
        Path(stream.name).replace(path)

    def failure(self, record: FailureRecord) -> None:
        self.event(identity(record.model_dump()), "failure", **record.model_dump(mode="json"))
        patch_errors = {"PATCH_APPLY_ERROR", "SYNTAX_ERROR", "IMPORT_ERROR", "ISOLATION_UNAVAILABLE"}
        if record.kind in patch_errors:
            self.state.patch_attempts = sum(
                event["type"] == "failure" and event.get("kind") in patch_errors
                for event in map(json.loads, (self.output / "search-events.jsonl").read_text().splitlines())
            )

    def full_epoch(self, epoch: int, trigger: str) -> dict:
        directory = self.output / "epochs" / str(epoch)
        schedule = directory / "schedule.json"
        if not schedule.exists():
            save(schedule, dict(epoch_id=epoch, trigger=trigger, baseline=self.state.best_harness_id,
                                starting_round=self.state.evolution_round,
                                pending=self.state.pending_full_ids[:self.spec.get("full_epoch", {}).get("max_candidates_to_validate", 3)]))
        plan = read(schedule)
        trigger = plan["trigger"]
        baseline = self.dag.versions[plan["baseline"]]
        full = self.spec.get("full_epoch", {})
        scored = []
        for key in plan["pending"]:
            version = self.dag.versions[key]
            report = validate_suite(self.evaluator, baseline, version, self.tasks["validation"],
                                    f"full:{epoch}:{key}", full.get("validation_repeats", 3), directory / key,
                                    cost_metric=full.get("cost_metric"))
            ref = str(directory / key / "full-evaluation.json")
            if ref not in version.full_evaluation_refs:
                version.full_evaluation_refs.append(ref)
            version.status = ("GLOBALLY_VERIFIED" if report["validity"] == "VALID" else "PENDING_FULL")
            if report["release_gate"] == "ACCEPT":
                scored.append((report["reward_delta"], -report["cost_delta"].get(full.get("cost_metric"), 0), key))
        best = self.dag.versions[max(scored)[2]] if scored else baseline
        best.status = "ACCEPTED"
        best.active = True
        self.dag.flush()
        refresh_needed = epoch == 0 or (trigger != "final_pending" and full.get("refresh_checkpoint_pool", True)
                                        and self.state.evolution_round < self.round_limit())
        if refresh_needed:
            pool = refresh(self.evaluator, best, self.tasks["exploration"], epoch, directory)
        else:
            previous_pool = directory.parent / str(epoch - 1) / "checkpoint-pool.json"
            pool = read(previous_pool) if previous_pool.is_file() and best.version_id == baseline.version_id else {}
            save(directory / "checkpoint-pool.json", pool)
        self.event(f"epoch:{epoch}:validation", "full_validation", baseline=baseline.version_id,
                   best=best.version_id, candidates=plan["pending"])
        self.event(f"epoch:{epoch}:refresh", "checkpoint_refresh", version=best.version_id,
                   task_ids=list(pool), performed=refresh_needed)
        self.state.pending_full_ids = [key for key in self.state.pending_full_ids
                                      if key not in plan["pending"] or self.dag.versions[key].status == "PENDING_FULL"]
        self.state.epoch_id, self.state.best_harness_id = epoch, best.version_id
        self.state.evaluated_rounds_since_full = 0
        self.persist()
        save(directory / "epoch-complete.json", {"best": best.version_id})
        return pool

    def jobs(self, pool: dict, version: str | None = None) -> list[tuple]:
        epoch = self.state.epoch_id
        version = version or self.state.best_harness_id
        section = self.spec.get("discovery", {})
        cp = self.spec.get("checkpoint", {})
        call = self.model.scope(f"discovery:{epoch}:{version}")
        usable = {key: report for key, report in pool.items() if report["status"] == "completed" and report.get("trajectory")}
        seed = self.spec.get("research", {}).get("seed", 42)
        usable = dict(sorted(usable.items(), key=lambda item: identity([seed, item[0]])))
        tasks = {task["task_id"]: task for task in self.tasks["exploration"]}
        anchors = {}
        for key, report in usable.items():
            try:
                found = discover(Path(report["trajectory"]), key, version, (report["score"]["rewards"] or {}).get("reward"),
                                 call, stage_size=section.get("stage_max_steps", 15),
                                 maximum=section.get("max_anchors_per_task", 6), llm=section.get("llm_anchors", True),
                                 metrics=report.get("metrics"))
                anchors.update({item.anchor_id: item for item in found})
            except ValueError as exc:
                self.failure(FailureRecord(kind="ANCHOR_ERROR", operation=key, attempt=1, detail=str(exc)))
        evidence_dir = self.output / "epochs" / str(epoch)
        if version != self.state.best_harness_id:
            evidence_dir = evidence_dir / "frontier" / version
        save(evidence_dir / "anchors.json",
             {key: item.model_dump(mode="json") for key, item in anchors.items()})
        jobs = []
        def add(mode, hypothesis, ids):
            item = build_job(epoch=epoch, version=version, mode=mode, hypothesis=hypothesis, anchor_ids=ids,
                             anchors=anchors, tasks=tasks, rollouts=usable, maximum=min(section.get("max_tasks_per_group", 5),
                             cp.get("max_cases_per_group", 5)), minimum=section.get("min_distinct_tasks", 2)
                             if section.get("grouping", True) else 1, include_controls=cp.get("include_controls", True),
                             attempts=cp.get("max_restore_attempts", 3), prefer_exact=cp.get("prefer_exact", True),
                             force_fresh=self.spec.get("research", {}).get("mode") == "full_only")
            if item[1].cases and all(old[0].job_id != item[0].job_id for old in jobs):
                jobs.append(item)
        try:
            for group in group_anchors(list(anchors.values()), call, maximum=section.get("max_groups_per_epoch", 8),
                                       grouping=section.get("grouping", True)):
                add("anchor_first", dict(hypothesis=group["mechanism"], target_component=group["component"],
                                         expected_effect=group["mechanism"], objective_metrics=["reward"],
                                         rationale=group["rationale"], controls=group["controls"]), group["anchor_ids"])
        except ValueError as exc:
            self.failure(FailureRecord(kind="GROUPING_ERROR", operation=f"epoch:{epoch}", attempt=1, detail=str(exc)))
        if section.get("source_driven", True) and usable:
            def validate_opportunities(value):
                for item in value["opportunities"]:
                    if any(not isinstance(item[name], str) or not item[name].strip()
                           for name in ("hypothesis", "target_component", "expected_effect")) or not (
                               isinstance(item["objective_metrics"], list) and item["objective_metrics"]
                               and all(isinstance(metric, str) for metric in item["objective_metrics"])):
                        raise ValueError("Incomplete source opportunity")
                return {"opportunities": value["opportunities"][:4]}
            try:
                opportunities = call("source_discovery", "proposer_a",
                    'Type A / source_discovery. Review source and outcomes including successes. Return {"opportunities":'
                    '[{"hypothesis":"","target_component":"","expected_effect":"","objective_metrics":["reward"]}]}.',
                    {"source": source_context(Path(self.dag.versions[version].source_ref)),
                     "outcomes": {key: report["score"]["rewards"] for key, report in usable.items()}},
                    validate_opportunities)
                for i, hypothesis in enumerate(opportunities["opportunities"]):
                    def validate_match(value):
                        ids = value["anchor_ids"]
                        if not isinstance(ids, list) or set(ids) - anchors.keys():
                            raise ValueError("Match cited unknown anchor")
                        return {"anchor_ids": ids}
                    matches = call(f"match:{i}", "proposer_a",
                                   'Type A / match_anchors. Use only supplied IDs. Return {"anchor_ids":[]} if no match.',
                                   {"opportunity": hypothesis, "anchors": [a.model_dump(mode="json") for a in anchors.values()]},
                                   validate_match)
                    add("candidate_first", hypothesis, matches["anchor_ids"])
            except ValueError as exc:
                self.failure(FailureRecord(kind="SOURCE_DISCOVERY_ERROR", operation=f"epoch:{epoch}", attempt=1, detail=str(exc)))
        branches = [[item for item in jobs if item[0].discovery_mode == mode]
                    for mode in ("anchor_first", "candidate_first")]
        interleaved = [branch[index] for index in range(max(map(len, branches))) for branch in branches
                       if index < len(branch)]
        return interleaved[:self.spec.get("evolution", {}).get("max_proposals_per_epoch", 6)]

    def frontier_jobs(self, epoch: int) -> list[tuple]:
        directory = self.output / "epochs" / str(epoch)
        jobs = self.jobs(read(directory / "checkpoint-pool.json"))
        settings = self.spec.get("dag", {})
        extra = settings.get("extra_frontier_parents", 0) if settings.get("branching", True) else 0
        eligible = [node for node in self.dag.versions.values() if node.active
                    and node.version_id != self.state.best_harness_id
                    and node.status in {"ACCEPTED", "GLOBALLY_VERIFIED", "PENDING_FULL"}
                    and node.local_evaluation_refs]
        for node in eligible[-extra:] if extra > 0 else []:
            pool = refresh(self.evaluator, node, self.tasks["exploration"], epoch,
                           directory / "frontier" / node.version_id)
            jobs.extend(self.jobs(pool, node.version_id))
        return jobs

    def evaluate(self, parent, candidate, group, descriptor, impact, directory, fresh: bool):
        cp = self.spec.get("checkpoint", {})
        minimum = cp.get("min_valid_cases", 2)
        if group.discovery_mode == "anchor_first" and not self.spec.get("discovery", {}).get("grouping", True):
            minimum = 1
        profile = run_group(self.evaluator, parent, candidate, group, descriptor, impact, directory,
                            minimum=minimum, coverage=cp.get("min_valid_fraction", 0.6),
                            fresh=fresh, allow_fresh=cp.get("allow_fresh_fallback", True))
        save(directory / "group-evaluation.json", profile.model_dump(mode="json"))
        ref = str(directory / "group-evaluation.json")
        if ref not in candidate.local_evaluation_refs:
            candidate.local_evaluation_refs.append(ref)
        self.dag.flush()
        return profile

    def reflect(self, call, profile, descriptor, candidate) -> dict:
        if profile.validity != "VALID":
            raise ValueError("Reflector requires a valid group")
        index = {key: value for key, value in profile.evidence_index.items() if key.endswith("/verifier")}
        events = [(key, value) for key, value in profile.evidence_index.items() if key not in index]
        index.update(events[:max(0, 80 - len(index))])
        effects = []
        for record in profile.case_results:
            diagnostic = record.get("effect", {})
            effects.append({"case_id": record["case"]["case_id"], "role": record["case"]["role"],
                            "validity": record["validity"], "mechanism": diagnostic.get("mechanism"),
                            "regression": diagnostic.get("regression"), "reward_delta": record.get("reward_delta"),
                            "checkpoint_origin": record["case"]["checkpoint_origin_version"]})
        payload = {
            "patch": descriptor, "candidate_version": candidate.version_id, "cases": effects,
            "task_deltas": profile.task_deltas, "cost_deltas": profile.cost_deltas, "evidence_index": index,
        }
        def validate_reflection(value):
            decision = Reflection.model_validate(value)
            decision.check_evidence(set(payload["evidence_index"]))
            return decision.model_dump(mode="json")
        try:
            return call("reflection", "reflector", REFLECT, payload, validate_reflection)
        except ModelTransportError:
            payload["evidence_index"] = {key: value for key, value in index.items() if key.endswith("/verifier")}
            payload["activated_case_ids"] = profile.activated_case_ids
            return call("reflection_from_verifiers", "reflector", REFLECT +
                        " This compact request carries the per-case verifier results and mechanism summary. "
                        "KEEP queues independent full validation. Report untested controls as uncertainty.",
                        payload, validate_reflection)

    def round_limit(self) -> int:
        return self.spec.get("evolution", {}).get("max_evolution_rounds", 30)

    def due(self) -> bool:
        return self.state.evaluated_rounds_since_full >= self.spec.get("full_epoch", {}).get("every_evolution_rounds", 5)

    def exhausted_budget(self) -> str | None:
        budget = self.spec.get("research", {}).get("search_budget", {})
        for limit, used in (("executor_tokens", self.state.executor_tokens_used),
                            ("task_seconds", self.state.task_seconds_used),
                            ("full_rollouts", self.state.full_rollout_count)):
            if limit in budget and used >= budget[limit]:
                return limit
        return None

    def commit_round(self, key: str, profile, candidate, decision: dict | None) -> None:
        # A durable receipt makes replay after a crash idempotent.
        receipt = self.output / "completed-rounds" / f"{key}.json"
        if not receipt.exists():
            save(receipt, {"valid": profile.validity == "VALID", "candidate": candidate.version_id, "decision": decision})
        if profile.validity == "VALID" and decision and decision["decision"] == "KEEP":
            candidate.active = True
            if candidate.status not in {"ACCEPTED", "GLOBALLY_VERIFIED"}:
                candidate.status = "PENDING_FULL"
                if candidate.version_id not in self.state.pending_full_ids:
                    self.state.pending_full_ids.append(candidate.version_id)
        self.dag.flush()
        receipts = [read(path) for path in (self.output / "completed-rounds").glob("*.json")]
        total = len({item["candidate"] for item in receipts if item["valid"]})
        self.state.evaluated_rounds_since_full += total - self.state.evolution_round
        self.state.evolution_round = total
        self.persist()

    def chain(self, job, group) -> bool:
        config = self.spec.get("evolution", {})
        parent = self.dag.versions[job.source_harness_id]
        reflection = previous = None
        for index in range(config.get("max_revisions_per_chain", 3) + 1):
            key = identity([job.job_id, index])
            directory = self.output / "jobs" / job.job_id / f"round-{index}"
            call = self.model.scope(key)
            outcome = directory / "outcome.json"
            if outcome.exists():
                prior = read(outcome)
                if not prior.get("candidate"):
                    return True
                candidate = self.dag.versions[prior["candidate"]]
                profile = GroupEvaluation.model_validate(read(directory / "group-evaluation.json"))
                reflection = prior.get("reflection")
                self.commit_round(key, profile, candidate, reflection)
            else:
                if self.state.evolution_round >= self.round_limit() or self.due() or self.exhausted_budget():
                    return False
                prompt = PROPOSE_A if not reflection else PROPOSE_B
                windows = []
                for case in group.cases:
                    if not case.trajectory_path:
                        continue
                    checksum, events = trajectory_evidence(Path(case.trajectory_path), case.task_id)
                    if checksum != case.trajectory_hash:
                        raise ValueError("A proposal source trajectory changed")
                    from minisweagent.evolver.trajectory import event_windows
                    centers = [case.intervention_step_id] if case.intervention_step_id is not None else []
                    windows.append({"case_id": case.case_id, "task_id": case.task_id, "role": case.role,
                                    "events": event_windows(events, centers, limit=15)})
                payload = {
                    "job": job.model_dump(mode="json"), "group": group.model_dump(mode="json"),
                    "parent": source_context(Path(parent.source_ref)),
                    "task_instructions": {case.task_id: (Path(case.task_path) / "instruction.md").read_text() for case in group.cases},
                    "output_contract": Proposal.model_json_schema(),
                    "effective_agent_config": AgentConfig(**read(Path(parent.config_ref)).get("agent", {})).model_dump(mode="json"),
                    "effective_environment_config": DockerEnvironmentConfig(**read(Path(parent.config_ref)).get("environment", {})).model_dump(mode="json"),
                    "observation_fields": {
                        "raw_output": "Original tool stdout/stderr. Null means unavailable; empty string means known empty output.",
                        "agent_visible_output": "Message shown to the Executor, including formatting tags and appended reminders.",
                        "trigger_matches": "observation_template trigger uses substring matching against raw_output, before formatting.",
                        "excerpt_limit": 2000,
                    },
                    "parent_config": read(Path(parent.config_ref)), "reflection": reflection, "previous_patch": previous,
                    "case_evidence": windows,
                    "previous_evidence": {
                        key: value for key, value in read(directory.parent / f"round-{index-1}" / "group-evaluation.json").items()
                        if key in {"task_deltas", "cost_deltas", "activated_case_ids", "valid_case_ids", "invalid_case_ids"}
                    } if index else None,
                }
                if index:
                    previous_profile = read(directory.parent / f"round-{index-1}" / "group-evaluation.json")
                    previous_index = previous_profile["evidence_index"]
                    payload["revision_evidence"] = {ref: previous_index[ref] for ref in reflection["evidence_refs"]
                                                    if ref in previous_index}
                source_available = bool(search_launcher())
                if not source_available:
                    prompt += (" No isolated source worker is configured. Propose only an observation_template "
                               "or timeout_recovery configuration change. Return an empty object if neither applies.")

                def validate_patch(value: dict) -> dict:
                    if not source_available and value.get("hook") == "source_patch":
                        raise ValueError("Source execution is unavailable; choose a configuration hook or return {}")
                    return validate(value)

                def validate_proposal(value):
                    if "inspect_files" in value:
                        files = value["inspect_files"]
                        read_sources(files, Path(parent.source_ref))
                        return {"inspect_files": files}
                    if reflection and not value:
                        raise ValueError("REVISE requires an implemented change. Return a corrected patch or "
                                         "inspect_files to read missing source; an empty proposal cannot fulfill REVISE.")
                    return validate_patch(value)
                role = "proposer_b" if reflection else "proposer_a"
                proposal = {}
                for inspection in range(config.get("max_source_inspections", 3) + 1):
                    proposal = call("proposal" if inspection == 0 else f"proposal:inspect:{inspection}",
                                    role, prompt, payload, validate_proposal)
                    if "inspect_files" not in proposal:
                        break
                    requested = payload.setdefault("requested_source", {})
                    requested.update(read_sources(proposal["inspect_files"], Path(parent.source_ref)))
                if "inspect_files" in proposal:
                    save(outcome, {"status": "inspection_budget_exhausted"})
                    return True
                prepared = prepare_candidate(self.dag, parent, proposal, directory, call,
                                             kind="revision" if reflection else "proposal",
                                             repair_limit=config.get("max_patch_repairs", 2), record=self.failure)
                if not prepared:
                    save(outcome, {"status": "invalid_patch" if proposal else "no_proposal"})
                    return True
                candidate, descriptor, impact, proposal = prepared
                if candidate.version_id == parent.version_id:
                    save(outcome, {"status": "no_change", "version_id": candidate.version_id})
                    return True
                profile = self.evaluate(parent, candidate, group, descriptor, impact, directory,
                                        job.evaluation_plan == "fresh_required")
                save(directory / "patch-evidence.json", {"descriptor": descriptor, "impact": impact})
                try:
                    reflection = self.reflect(call, profile, descriptor, candidate) if profile.validity == "VALID" else None
                except (ModelBudget, ValueError) as exc:
                    self.failure(FailureRecord(kind="REFLECTION_ERROR", operation=key, attempt=1, detail=str(exc)))
                    reflection = None
                save(outcome, redact(dict(candidate=candidate.version_id, reflection=reflection, proposal=proposal,
                                         status="evaluated" if reflection else "insufficient_evidence")))
                self.commit_round(key, profile, candidate, reflection)
            if not reflection or reflection["decision"] == "KEEP":
                return True
            if self.due() or self.state.evolution_round >= self.round_limit():
                return False
            parent = candidate
            previous = read(outcome).get("proposal")
        return True

    def try_merges(self, epoch: int) -> None:
        from itertools import combinations

        settings = self.spec.get("dag", {})
        if not settings.get("merge", True) or self.due() or self.state.evolution_round >= self.round_limit() or self.exhausted_budget():
            return
        eligible = [node for node in self.dag.versions.values() if node.active and node.status in {
            "PENDING_FULL", "GLOBALLY_VERIFIED", "ACCEPTED"
        } and node.local_evaluation_refs]
        tried = sum(1 for path in (self.output / "merges").glob("*/checkpoint-group.json")
                    if read(path)["source_epoch_id"] == epoch)
        for left, right in combinations(eligible, 2):
            ancestor = self.dag.common_ancestor(left.version_id, right.version_id)
            if not ancestor or ancestor in (left.version_id, right.version_id):
                continue
            key = identity(sorted([left.version_id, right.version_id]))
            directory = self.output / "merges" / key
            outcome = directory / "outcome.json"
            if outcome.exists():
                saved = read(outcome)
                if saved.get("candidate"):
                    version = self.dag.versions[saved["candidate"]]
                    profile = GroupEvaluation.model_validate(read(directory / "group-evaluation.json"))
                    self.commit_round(key, profile, version, saved.get("reflection"))
                continue
            if not (directory / "checkpoint-group.json").exists():
                if tried >= settings.get("max_merge_attempts_per_epoch", 2):
                    return
                tried += 1
            parents = [read(Path(node.local_evaluation_refs[-1])) for node in (left, right)]
            metric = self.spec.get("full_epoch", {}).get("cost_metric")
            retained_tasks, _ = retained_benefits(parents[0], parents, metric)
            if not retained_tasks:
                continue
            case_map = {}
            descriptors, impacts = [], []
            for node, profile in zip((left, right), parents):
                patch_file = Path(node.local_evaluation_refs[-1]).with_name("patch-evidence.json")
                if patch_file.is_file():
                    patch = read(patch_file)
                    hook = patch["descriptor"]
                    descriptors.extend(hook.get("constituents") or [hook])
                    impacts.append(patch["impact"])
                for item in profile["case_results"]:
                    case = item["case"]
                    cid = case["case_id"]
                    case_map.setdefault(cid, case | {"case_id": identity([key, cid])})
            group = CheckpointGroup(group_id=key, source_epoch_id=epoch, discovery_mode="merge",
                                    mechanism_summary="Joint replay of both branches' target and control tasks",
                                    anchor_ids=sorted({aid for c in case_map.values() for aid in c["anchor_ids"]}),
                                    cases=list(case_map.values()), coverage={"retention_tasks": sorted(retained_tasks)},
                                    provenance={"branches": [left.version_id, right.version_id], "ancestor": ancestor})
            save(directory / "checkpoint-group.json", group.model_dump(mode="json"))
            repaired = False
            try:
                candidate = merge(self.dag, left.version_id, right.version_id)
            except MergeConflict as exc:
                self.failure(FailureRecord(kind="MERGE_CONFLICT", operation=key, attempt=1, detail=str(exc)))
                repair_limit = settings.get("merge_repair_attempts", 0)
                if not repair_limit:
                    save(outcome, {"status": "conflict"})
                    continue
                call = self.model.scope(f"merge-repair:{key}")
                try:
                    proposal = call("merge_repair", "proposer_b",
                                    PROPOSE_B + " Resolve the merge conflict against the left parent. Preserve both mechanisms.",
                                    {"conflict": str(exc), "branches": [
                                        {"version": node.version_id, "source": source_context(Path(node.source_ref)),
                                         "config": read(Path(node.config_ref)), "patch_ids": node.patch_ids}
                                        for node in (left, right)], "patches": descriptors}, validate)
                    prepared = prepare_candidate(self.dag, left, proposal, directory / "repair", call, kind="merge",
                                                 repair_limit=repair_limit - 1, record=self.failure,
                                                 merged=[left.version_id, right.version_id])
                except ValueError as error:
                    self.failure(FailureRecord(kind="MERGE_REPAIR_ERROR", operation=key, attempt=1, detail=str(error)))
                    prepared = None
                if not prepared:
                    save(outcome, {"status": "repair_failed"})
                    continue
                candidate = prepared[0]
                repaired = True
            if candidate.version_id in {left.version_id, right.version_id, ancestor}:
                save(outcome, {"status": "duplicate"})
                continue
            descriptor = dict(hook="observation_template", marker="", reminder="", trigger="", constituents=descriptors)
            merged_impact = {flag: any(item.get(flag) for item in impacts)
                             for flag in ("affects_prefix", "state_contract_changed")}
            fresh = repaired or len(descriptors) != 2 or candidate.worker or any(item["hook"] == "source_patch" for item in descriptors)
            profile = self.evaluate(self.dag.versions[ancestor], candidate, group, descriptor, merged_impact, directory, fresh)
            save(directory / "patch-evidence.json", {"descriptor": descriptor, "impact": merged_impact})
            _, retained = retained_benefits(profile.model_dump(mode="json"), parents, metric,
                                            case_ids={key: case["case_id"] for key, case in case_map.items()})
            decision = None
            if retained:
                try:
                    decision = self.reflect(self.model.scope(f"merge:{key}"), profile, descriptor, candidate)
                except (ModelBudget, ValueError) as exc:
                    self.failure(FailureRecord(kind="REFLECTION_ERROR", operation=key, attempt=1, detail=str(exc)))
            save(outcome, {"candidate": candidate.version_id, "retained": retained, "reflection": decision})
            self.commit_round(key, profile, candidate, decision)
            if retained and decision and decision["decision"] == "KEEP" and self.spec.get("full_epoch", {}).get("trigger_on_high_value_merge", True):
                self.event(f"merge:{key}:priority", "high_value_merge", candidate=candidate.version_id)
                self.state.evaluated_rounds_since_full = max(
                    self.state.evaluated_rounds_since_full,
                    self.spec.get("full_epoch", {}).get("every_evolution_rounds", 5),
                )
                self.persist()
            if self.due() or self.state.evolution_round >= self.round_limit():
                return

    def metrics(self) -> dict:
        raw = [read(path) for path in (self.output / "role-interactions").glob("*.json")]
        discovery = [item for item in raw if item["operation"].startswith("anchors:")]
        discover_attempts = sum(len(item["audit"]) for item in discovery)
        groups = [read(path) for path in self.output.rglob("group-evaluation.json")]
        cases = [case for group in groups for case in group["case_results"]]
        valid = sum(len(group["valid_case_ids"]) for group in groups)
        targets = [case["case"]["case_id"] in group["activated_case_ids"]
                   for group in groups for case in group["case_results"]
                   if case["validity"] == "VALID" and case["case"]["role"] != "control"]
        comparison = []
        for file in (self.output / "epochs").glob("*/*/full-evaluation.json"):
            report = read(file)
            local = [g for g in groups if g["candidate_version_id"] == report["candidate_version"]
                     and g["parent_version_id"] == report["baseline_version"] and g["validity"] == "VALID"]
            if local and report["validity"] == "VALID":
                deltas = local[-1]["task_deltas"].values()
                delta = sum(deltas) / len(deltas)
                comparison.append((delta > 0) == (report["reward_delta"] > 0))
        mergers = [read(path) for path in (self.output / "merges").glob("*/outcome.json")]
        candidates = {group["candidate_version_id"] for group in groups}
        return {
            "anchor_validity": sum(not attempt.get("format_error") and attempt.get("parsed_response") is not None
                                   for item in discovery for attempt in item["audit"]) / discover_attempts if discover_attempts else None,
            "checkpoint_match_rate": sum(bool(case["case"]["source_checkpoint_id"]) for case in cases) / len(cases) if cases else None,
            "valid_paired_rate": valid / len(cases) if cases else None,
            "target_activation_rate": sum(targets) / len(targets) if targets else None,
            "group_task_coverage": [len(group["task_deltas"]) for group in groups],
            "local_to_full_agreement": sum(comparison) / len(comparison) if comparison else None,
            "candidate_acceptance_rate": sum(self.dag.versions[key].status == "ACCEPTED" for key in candidates) / len(candidates)
            if candidates else None,
            "merge_retention_rate": sum(item.get("retained", False) for item in mergers) / len(mergers) if mergers else None,
            "full_rollout_count": self.state.full_rollout_count, "model_call_count": self.state.model_calls_used,
            "model_token_cost": self.state.model_tokens_used,
            "executor_token_cost": self.state.executor_tokens_used, "task_seconds": self.state.task_seconds_used,
        }

    def checkpoint_pool_staleness(self, epoch: int) -> list[str]:
        full = self.spec.get("full_epoch", {})
        if not full.get("refresh_checkpoint_pool", True):
            return []
        root = self.output / "epochs" / str(epoch)
        pool = read(root / "checkpoint-pool.json")
        usable = [item for item in pool.values() if item["status"] == "completed"
                  and item.get("trajectory") and Path(item["trajectory"]).is_file()]
        reasons = []
        if any(item["version_id"] != self.state.best_harness_id for item in pool.values()):
            reasons.append("source_harness_changed")
        minimum = full.get("min_usable_exploration_tasks", min(2, len(self.tasks["exploration"])))
        if len(usable) < minimum:
            reasons.append("insufficient_usable_rollouts")
        attempted = {}
        for location in (self.output / "jobs").glob("*/checkpoint-group.json"):
            group = read(location)
            if group["source_epoch_id"] != epoch or group["provenance"].get("version") != self.state.best_harness_id:
                continue
            for evaluation in location.parent.glob("round-*/group-evaluation.json"):
                for record in read(evaluation)["case_results"]:
                    attempts = [attempt for attempt in record["attempts"] if attempt.get("checkpoint")
                                and (attempt["validity"] == "VALID" or attempt.get("failure_kind") == "CHECKPOINT_INCOMPATIBLE")]
                    if attempts:
                        key = (record["case"]["task_id"], record["case"]["source_checkpoint_id"])
                        attempted[key] = attempted.get(key, False) or any(
                            attempt["validity"] == "VALID" for attempt in attempts)
        if attempted and 1 - sum(attempted.values()) / len(attempted) > full.get("max_checkpoint_incompatibility_rate", 0.5):
            reasons.append("checkpoint_incompatibility")
        return reasons

    def stalled_refreshes(self, epoch: int) -> int:
        count = 0
        for prior in range(epoch, 0, -1):
            path = self.output / "epochs" / str(prior) / "schedule.json"
            if not path.is_file():
                break
            plan = read(path)
            if plan.get("starting_round") != self.state.evolution_round or plan["trigger"] != "stale_checkpoint_pool":
                break
            count += 1
        return count

    def run(self) -> dict:
        if self.state.status == "complete":
            return read(self.output / "search-report.json")
        max_epochs = self.spec.get("full_epoch", {}).get("max_epochs", self.round_limit() + 1)
        try:
            if not (self.output / "epochs/0/epoch-complete.json").exists():
                self.full_epoch(0, "initial")
            while self.state.evolution_round < self.round_limit() and self.state.epoch_id < max_epochs:
                if limit := self.exhausted_budget():
                    self.event(f"budget:{limit}", "budget_stop", reason=limit)
                    break
                epoch = self.state.epoch_id
                self.try_merges(epoch)
                if self.due() or self.state.evolution_round >= self.round_limit():
                    self.full_epoch(epoch + 1, "merge")
                    continue
                for job, group in self.frontier_jobs(epoch):
                    location = self.output / "jobs" / job.job_id
                    save(location / "proposal-job.json", job.model_dump(mode="json"))
                    save(location / "checkpoint-group.json", group.model_dump(mode="json"))
                    if job.job_id not in self.state.proposal_job_ids:
                        self.state.proposal_job_ids.append(job.job_id)
                self.persist()
                for key in self.state.proposal_job_ids:
                    directory = self.output / "jobs" / key
                    if (directory / "done.json").exists():
                        continue
                    job = ProposalJob.model_validate(read(directory / "proposal-job.json"))
                    group = CheckpointGroup.model_validate(read(directory / "checkpoint-group.json"))
                    try:
                        if self.chain(job, group):
                            save(directory / "done.json", {"job_id": key})
                    except ValueError as exc:
                        self.failure(FailureRecord(kind="JOB_ERROR", operation=key, attempt=1, detail=str(exc)))
                        save(directory / "done.json", {"job_id": key, "failed": True})
                    if self.due() or self.state.evolution_round >= self.round_limit() or self.exhausted_budget():
                        break
                if limit := self.exhausted_budget():
                    self.event(f"budget:{limit}", "budget_stop", reason=limit)
                    break
                self.try_merges(epoch)
                if self.due():
                    self.full_epoch(epoch + 1, "periodic")
                    continue
                full = self.spec.get("full_epoch", {})
                stale = self.checkpoint_pool_staleness(epoch) if full.get("trigger_on_checkpoint_pool_staleness", True) else []
                if not stale or self.stalled_refreshes(epoch) >= full.get("max_stalled_refreshes", 1):
                    self.event(f"epoch:{epoch}:search-stop", "search_exhausted", staleness=stale)
                    break
                self.event(f"epoch:{epoch}:stale-pool", "checkpoint_pool_stale", reasons=stale)
                self.full_epoch(epoch + 1, "stale_checkpoint_pool")
        except ModelBudget as exc:
            self.event("budget:model", "budget_stop", reason=str(exc))
        remaining = set(self.state.pending_full_ids)
        while remaining:
            batch = self.state.pending_full_ids[:self.spec.get("full_epoch", {}).get("max_candidates_to_validate", 3)]
            if not batch or not (set(batch) & remaining):
                break
            self.full_epoch(self.state.epoch_id + 1, "final_pending")
            remaining.difference_update(batch)
            # Preserve inconclusive candidates for audit without blocking other candidates.
            self.state.pending_full_ids.sort(key=lambda key: key not in remaining)
            self.persist()
        best = self.dag.versions[self.state.best_harness_id]
        original = self.dag.versions[self.protocol["initial_version"]]
        holdout = validate_suite(self.evaluator, original, best, self.tasks["holdout"], "holdout", 1,
                                 self.output / "holdout", cost_metric=self.spec.get("full_epoch", {}).get("cost_metric"))
        self.persist()
        result = dict(schema_version=1, state=self.state.model_dump(mode="json") | {"status": "complete"}, best=best.model_dump(mode="json"),
                      holdout=holdout, metrics=self.metrics(), wall_time=time.time() - self.protocol["started_at"])
        save(self.output / "search-report.json", result)
        self.state.status = "complete"
        self.persist()
        return result
