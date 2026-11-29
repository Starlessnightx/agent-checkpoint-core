"""Prepare one immutable candidate and enforce the existing source isolation boundary."""

import os
import subprocess
from pathlib import Path

from minisweagent.evolver.analysis import read
from minisweagent.evolver.case_runner import prepare_configuration, prepare_source
from minisweagent.evolver.harness_dag import HarnessDAG, identity
from minisweagent.evolver.patch_impact import analyze_patch_impact
from minisweagent.evolver.prompts import PROPOSE_B
from minisweagent.evolver.schemas import FailureRecord, Proposal
from minisweagent.evolver.source_patch import configured_launcher, source_context
from minisweagent.evolver.workflow import describe


def search_launcher() -> list[str]:
    launcher = configured_launcher()
    if launcher and os.getenv("MINI_EVOLVER_SOURCE_LAUNCHER") != "isolated-docker":
        if os.getenv("MINI_EVOLVER_EXTERNAL_ISOLATION") != "verified":
            raise ValueError("The external launcher must enforce the isolated Worker contract")
    return launcher


def validate(value: dict) -> dict:
    if not value:
        return {}
    value = dict(value)
    for field in ("target_hook", "target", "hook"):
        nested = value.get(field)
        if isinstance(nested, dict):
            if field != "hook" and not nested.get("hook"):
                raise ValueError(f"{field}.hook is required; use a top-level hook string")
            value.pop(field)
            for key, item in nested.items():
                if key in value and value[key] != item:
                    raise ValueError(f"Conflicting top-level and nested values for {key}")
                value[key] = item
    if "hook" not in value:
        raise ValueError("Missing top-level hook; choose observation_template, timeout_recovery or source_patch")
    candidate = Proposal.model_validate(value).model_dump(mode="json", exclude_none=True)
    describe(candidate)
    if "target_behaviors" in value:
        behaviors = value["target_behaviors"]
        if not isinstance(behaviors, list) or any(not isinstance(item, dict) or not item or
                set(item) - {"command", "output_contains"} or
                any(not isinstance(v, str) or not v.strip() or len(v) > 500 for v in item.values()) for item in behaviors):
            raise ValueError("Target behavior needs a literal command or observation substring")
        candidate["target_behaviors"] = behaviors
    return candidate


def prepare_candidate(dag: HarnessDAG, parent, proposed: dict, directory: Path, call, *,
                      kind: str, repair_limit: int, record, merged: list[str] | None = None):
    from minisweagent.mini_checkpoint.cli import make_model
    from minisweagent.mini_checkpoint.repository import Repository

    config = read(Path(parent.config_ref))
    base = Path(parent.source_ref)
    for attempt in range(repair_limit + 1):
        if not proposed:
            return None
        descriptor = describe(proposed) | {"target_behaviors": proposed.get("target_behaviors", [])}
        try:
            worker = parent.worker
            source = base
            effective = config
            if descriptor["hook"] == "source_patch":
                launch = search_launcher()
                if not launch:
                    record(FailureRecord(kind="ISOLATION_UNAVAILABLE", operation=str(directory), attempt=attempt + 1,
                                         detail="Automatic source execution requires the configured isolated launcher"))
                    return None
                target = directory / f"patch-{attempt:03}"
                if target.exists():
                    from uuid import uuid4
                    target.rename(target.with_name(f"{target.name}-partial-{uuid4().hex[:8]}"))
                staged, _ = prepare_source(proposed["diff"], target, launch, base)
                source, worker = staged.root, True
                descriptor["changed_files"] = staged.files
                descriptor["patch_sha256"] = staged.tree_sha256
            elif descriptor["hook"] == "timeout_recovery":
                _, environment = prepare_configuration({}, config.get("environment", {}), descriptor)
                effective = config | {"environment": environment}
            else:
                model_config = dict(config["model"])
                model_class = model_config.pop("model_class", None)
                settings = model_config if "observation_template" in model_config else make_model(model_config, model_class).config.model_dump(mode="json")
                patched, _ = prepare_configuration(settings, {}, descriptor)
                effective = config | {"model": patched | ({"model_class": model_class} if model_class else {})}
            Repository(dag.root / "validation-store")._safe(effective)
            impact = analyze_patch_impact(descriptor, source, proposed.get("diff", ""))
            node = dag.add(source, effective, parent=parent.version_id, kind=kind, patches=[identity(proposed)],
                           worker=worker, merged=merged)
            return node, descriptor, impact, proposed
        except (ValueError, SyntaxError, ImportError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            failure = {SyntaxError: "SYNTAX_ERROR", ImportError: "IMPORT_ERROR"}.get(type(exc), "PATCH_APPLY_ERROR")
            detail = str(exc)
            if isinstance(exc, subprocess.CalledProcessError):
                for stream in (exc.stdout, exc.stderr):
                    if stream:
                        detail += "\n" + (stream.decode(errors="replace") if isinstance(stream, bytes) else stream)
            record(FailureRecord(kind=failure, operation=str(directory), attempt=attempt + 1, detail=detail[:4000]))
            if attempt == repair_limit:
                return None
            def validate_repair(value: dict) -> dict:
                if not value:
                    raise ValueError("The failed patch requires repair. Return a complete replacement patch.")
                return validate(value)

            proposed = call(f"repair:{attempt}", "proposer_b", PROPOSE_B +
                            " Technical repair only. Apply against the same supplied actual parent. "
                            "All source changes must be under src/minisweagent. Describe suggested tests without "
                            "adding files outside that directory.",
                            {"parent": source_context(base), "failure": detail[:4000], "proposal": proposed,
                             "output_contract": Proposal.model_json_schema()}, validate_repair)
    return None
