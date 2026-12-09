"""Shared candidate preparation and Harbor execution contracts."""

import json
from pathlib import Path

from minisweagent.evolver.source_patch import SourcePatch, stage


def prepare_source(diff: str, destination: Path, launcher: list[str], base: Path | None) -> tuple[SourcePatch, dict]:
    source = stage(diff, destination, launcher, base)
    runtime = source.revision()
    if runtime.get("source_patch_sha256") != source.sha256:
        raise ValueError("Candidate worker returned the wrong patch identity")
    source.verify_tree()
    return source, runtime


def candidate_settings(settings: dict, descriptor: dict) -> dict:
    if descriptor["hook"] != "observation_template":
        return dict(settings)
    template = settings["observation_template"]
    if descriptor["marker"] in template:
        raise ValueError("Candidate reminder is already present in source Harness")
    # All supported checkpoint model formatters pass the command output to Jinja as output.
    trigger = json.dumps(descriptor["trigger"], ensure_ascii=False)
    reminder = json.dumps(descriptor["marker"] + " " + descriptor["reminder"], ensure_ascii=False)
    suffix = "{% if " + trigger + " in output.output %}\n{{ " + reminder + " }}{% endif %}"
    return settings | {"observation_template": template + suffix}


def prepare_configuration(model: dict, environment: dict, descriptor: dict) -> tuple[dict, dict]:
    environment = environment | ({"timeout_recovery": descriptor["policy"]}
                                 if descriptor["hook"] == "timeout_recovery" else {})
    interpreter = environment.get("interpreter", ["bash", "-lc"])
    if descriptor["hook"] == "timeout_recovery" and interpreter != ["bash", "-lc"]:
        raise ValueError("Timeout recovery requires the standard Bash tool interpreter")
    return candidate_settings(model, descriptor), environment


def replay_intervention(repo, checkpoint: dict, state: dict, effective: dict, runtime: dict,
                        reason: str, *, audit_revision: bool = False, exact: bool = True) -> tuple[str | None, str | None]:
    from minisweagent.mini_checkpoint.tree_cli import revision_manifest

    changes = repo.differences({"config": state["config"], "revision": state["revision"]},
                               {"config": effective, "revision": runtime})
    target = repo.create_revision(revision_manifest(effective) | runtime) if changes or audit_revision else None
    intervention = repo.create_intervention(checkpoint["revision_id"], target, changes, reason) if changes and exact else None
    return target, intervention


def run_case(*, task: Path, store: Path, output: Path, source: SourcePatch | None = None, **settings) -> dict:
    from minisweagent.mini_checkpoint.harbor_runner import run

    if source:
        source.verify_tree()
    if settings.get("checkpoint"):
        settings.setdefault("tail_policy", "discard-in-isolated-clone")
    report = run(task=task, store=store, output=output, **settings, **(source.options if source else {}))
    if source:
        source.verify_tree()
    return report


def restore_failed(report: dict, repo) -> bool:
    if report["status"] != "failed" or report.get("new_model_calls"):
        return False
    metrics = (repo.get_run(report["run_id"])["metrics"] or {}) if report.get("run_id") else {}
    return not metrics.get("continuation_calls")


def recover_evaluation(protocol, baseline: dict, candidate: dict, store: Path):
    """Compare completed attempts before deciding whether to try a new boundary."""
    from minisweagent.evolver.paired_runner import branch, compare

    return compare(protocol, branch(baseline, store), branch(candidate, store))
