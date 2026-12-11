import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from agent_repair_grpo.experiment_tree import TaskArtifactTree
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import digest
from minisweagent.mini_checkpoint.tree_coordinator import TreeCoordinator
from minisweagent.mini_checkpoint.agent_adapter import revision
from minisweagent.mini_checkpoint.tree_cli import configured, revision_manifest, batch_spec
from minisweagent.config import get_config_from_spec
from minisweagent.models import get_model


def _override_model_endpoint(model) -> None:
    """Override the model_name and api_base on a live model object so it calls
    the active LLM endpoint, without changing the config that flows into the
    revision/intervention layer (which would trigger a Conflict)."""
    if os.environ.get("BINGXING_MODEL"):
        name = os.environ["BINGXING_MODEL"]
        if "/" not in name:
            name = "openai/" + name
        model.config.model_name = name
    if os.environ.get("BINGXING_URL"):
        base = os.environ["BINGXING_URL"].rstrip("/").removesuffix("/chat/completions")
        kwargs = dict(model.config.model_kwargs) if model.config.model_kwargs else {}
        kwargs["api_base"] = base
        model.config.model_kwargs = kwargs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--framework-source", type=Path, required=True)
    parser.add_argument("--source-step", type=int, default=7)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    row = next(item for item in rows if item["instance_id"] == args.instance)
    os.environ["OPENAI_API_KEY"] = os.environ["BINGXING_TOKEN"]
    if os.environ.get("BINGXING_URL"):
        os.environ["OPENAI_API_BASE"] = os.environ["BINGXING_URL"].rstrip("/").removesuffix("/chat/completions")
    if os.environ.get("BINGXING_MODEL"):
        # Prefix with openai/ so litellm uses the OpenAI-compatible provider against OPENAI_API_BASE.
        model_name = os.environ["BINGXING_MODEL"]
        if "/" not in model_name:
            model_name = "openai/" + model_name
        os.environ["MSWEA_MODEL_NAME"] = model_name
    task_root = args.root / "tasks" / args.instance
    version_root = task_root / "repairs" / args.version
    strategy = json.loads((version_root / "strategy.json").read_text())
    if strategy.get("generation_status") not in {"evolver_reflector_revision", "evolver_proposer"}:
        raise ValueError("Repair version is not an accepted Evolver proposal")
    candidate_source = version_root / "agent-framework"
    package_file = candidate_source / "src/minisweagent/agents/default.py"
    compile(package_file.read_text(), str(package_file), "exec")

    baseline = json.loads((task_root / "baseline" / "run-summary.json").read_text())
    repo = Repository(task_root / "checkpoints")
    head_record = repo.get_checkpoint(baseline["checkpoint_head"])
    baseline.setdefault("checkpoint_branch_id", head_record["branch_id"])
    baseline.setdefault("checkpoint_task_id", head_record["task_id"])
    try:
        source = repo.find_step(baseline["checkpoint_branch_id"], before_step=args.source_step)
    except ValueError:
        preceding = [c for c in repo.ancestors(baseline["checkpoint_head"], limit=10000)
                     if c["decision_cursor"] < args.source_step and c["boundary_kind"] in ("initial", "after_step")]
        if not preceding:
            raise ValueError("No checkpoint precedes the requested suspicious node")
        source = max(preceding, key=lambda c: c["decision_cursor"])
    source_checkpoint = source["id"]
    plan = repo.resolve_restore_plan(source_checkpoint, verify=True)
    state = repo.load_agent(source_checkpoint)
    model_config = state["config"]["model"]["config"]
    model = get_model(config=model_config)
    agent_config = state["config"]["agent"]
    environment_config = state["config"]["environment"] | {"image": plan["base_contract"]["image_id"]}
    trajectory = version_root / "run" / "trajectory.json"
    agent_overrides = {"output_path": trajectory, "step_limit": 100}
    agent_config = agent_config | agent_overrides
    effective = configured(model, agent_config, environment_config)

    target_revision = revision_manifest(effective)
    target_revision_id = repo.create_revision(target_revision)
    source_revision_id = repo.get_checkpoint(source_checkpoint)["revision_id"]
    target_runtime_revision = revision()
    changes = Repository.differences(
        {"config": state["config"], "revision": state["revision"]},
        {"config": effective, "revision": target_runtime_revision},
    )
    if not changes:
        raise ValueError("Candidate source revision is identical to the checkpoint")
    intervention_id = repo.create_intervention(
        source_revision_id, target_revision_id, changes,
        "Apply the isolated Evolver Agent source patch while retaining the original checkpoint framework.",
    )

    task_row = repo._one("tasks", baseline["checkpoint_task_id"])
    spec = batch_spec(
        baseline["checkpoint_task_id"], target_revision_id, effective,
        source=source_checkpoint,
        verifier=hashlib.sha256(json.dumps(
            {k: row.get(k) for k in ("FAIL_TO_PASS", "PASS_TO_PASS")}, sort_keys=True
        ).encode()).hexdigest(),
        intervention=intervention_id,
    )
    spec["baseline_revision_id"] = source_revision_id
    spec["candidate_revision_id"] = target_revision_id
    attempt_name = args.version + "-" + str(int(time.time()))
    batch_id = repo.create_batch(attempt_name, spec)
    branch_id = repo.fork(source_checkpoint, attempt_name, batch_id, baseline["checkpoint_task_id"])
    run = repo.start_run(
        branch_id, target_revision_id, digest(effective),
        intervention_id=intervention_id, tail_policy="discard-in-isolated-clone",
    )

    trajectory = version_root / "run" / "trajectory.json"
    agent_overrides = {"output_path": trajectory, "step_limit": 100}
    coordinator = TreeCoordinator(repo, run, every=1)
    agent = None
    status = "failed"
    result = {}
    error = None
    started = time.time()
    try:
        agent = coordinator.restore_agent(model, agent_overrides=agent_overrides)
        # Override the model endpoint AFTER restore_agent (which calls
        # adapter_intervention and checks config consistency). The agent
        # holds a reference to the same model object, so this makes
        # continue_run() use the active endpoint without triggering Conflict.
        if os.environ.get("BINGXING_MODEL") or os.environ.get("BINGXING_URL"):
            _override_model_endpoint(model)
        result = agent.continue_run()
        try:
            agent.save(trajectory)
        except Exception as save_err:
            error = error or {"type": "SaveError", "message": str(save_err)[:1000]}
        status = result.get("exit_status") or "completed"
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        status = type(exc).__name__
    finally:
        if agent is not None:
            try:
                agent.save(trajectory)
            except Exception:
                pass  # save may fail if the patched serialize is broken
            try:
                patch_result = subprocess.run(
                    [agent.env.config.executable, "exec", agent.env.container_id, "bash", "-lc", "git diff --binary"],
                    capture_output=True, timeout=90,
                )
                patch_path = version_root / "run" / "patch.diff"
                if patch_result.returncode == 0:
                    patch_path.write_bytes(patch_result.stdout)
                else:
                    error = error or {"type": "PatchExportError", "message": patch_result.stderr.decode(errors="replace")[-2000:]}
            except Exception as exc:
                error = error or {"type": "PatchExportError", "message": str(exc)[:1000]}
        try:
            coordinator.close("failed" if error else "completed", {"source_checkpoint_id": source_checkpoint, "agent_exit_status": status})
        except Exception as exc:
            error = error or {"type": "CheckpointCloseError", "message": str(exc)[:1000]}
            status = status if status != "failed" else "CheckpointCloseError"

    head = coordinator.parent
    checkpoint_count = len(repo.ancestors(head)) if head else 0
    verified = bool(repo.resolve_restore_plan(head, verify=True)["verified"]) if head else False
    summary = {
        "instance_id": args.instance,
        "version": args.version,
        "status": status,
        "error": error,
        "source_step_id": args.source_step,
        "source_checkpoint_id": source_checkpoint,
        "source_checkpoint_decision_cursor": source["decision_cursor"],
        "trajectory": str(trajectory),
        "patch": str(version_root / "run" / "patch.diff"),
        "checkpoint_store": str(task_root / "checkpoints"),
        "checkpoint_branch_id": branch_id,
        "checkpoint_run_id": run["id"],
        "checkpoint_head": head,
        "checkpoint_count": checkpoint_count,
        "checkpoint_verified": verified,
        "captures": coordinator.events,
        "continuation_calls": (agent.n_calls - state["n_calls"]) if agent else 0,
        "result": {"exit_status": result.get("exit_status"), "submission_chars": len(result.get("submission", ""))},
        "elapsed_seconds": round(time.time() - started, 3),
    }
    attempt_dir = version_root / "run" / "attempts"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    (attempt_dir / (run["id"] + ".json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (version_root / "run" / "run-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    TaskArtifactTree(args.root, args.instance, args.framework_source).verify_checkpoint_framework(args.version)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
