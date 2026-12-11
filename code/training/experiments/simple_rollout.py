"""Simplified rollout that bypasses the checkpoint intervention/revision layer.

Loads checkpoint state directly, creates the agent with the patched framework
and active LLM endpoint, runs continue_run(), saves trajectory + patch.
Use when the full checkpoint replay pipeline has stale intervention conflicts.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--source-step", type=int, default=7)
    args = parser.parse_args()

    task_root = args.root / "tasks" / args.instance
    version_root = task_root / "repairs" / args.version
    strategy = json.loads((version_root / "strategy.json").read_text(encoding="utf-8"))

    # Load the checkpoint state via the repository (read-only, no intervention).
    sys.path.insert(0, str(args.root / "agent-checkpoint-core-main" / "src"))
    sys.path.insert(0, str(args.root / "training"))
    sys.path.insert(0, str(version_root / "agent-framework" / "src"))

    from minisweagent.mini_checkpoint.repository import Repository
    from minisweagent.mini_checkpoint.storage import digest
    from minisweagent.models import get_model
    from minisweagent.config import get_config_from_spec
    from minisweagent.mini_checkpoint.tree_coordinator import TreeCoordinator

    baseline = json.loads((task_root / "baseline" / "run-summary.json").read_text(encoding="utf-8"))
    repo = Repository(str(task_root / "checkpoints"))
    head_record = repo.get_checkpoint(baseline["checkpoint_head"])

    # Find the checkpoint before the suspicious step.
    try:
        source = repo.find_step(head_record["branch_id"], before_step=args.source_step)
    except ValueError:
        preceding = [c for c in repo.ancestors(baseline["checkpoint_head"], limit=10000)
                     if c["decision_cursor"] < args.source_step
                     and c["boundary_kind"] in ("initial", "after_step")]
        if not preceding:
            raise ValueError("No checkpoint precedes the requested suspicious node")
        source = max(preceding, key=lambda c: c["decision_cursor"])

    source_checkpoint = source["id"]
    state = repo.load_agent(source_checkpoint)
    model_config = state["config"]["model"]["config"]
    model = get_model(config=model_config)

    # Override model endpoint on the live object (after get_model, no intervention).
    if os.environ.get("BINGXING_MODEL"):
        name = os.environ["BINGXING_MODEL"]
        if "/" not in name:
            name = "openai/" + name
        model.config.model_name = name
    if os.environ.get("BINGXING_URL"):
        base = os.environ["BINGXING_URL"].rstrip("/").removesuffix("/chat/completions")
        kwargs = dict(model.config.model_kwargs) if model.config.model_kwargs else {}
        kwargs["api_base"] = base
        kwargs["api_key"] = os.environ["BINGXING_TOKEN"]
        # Disable thinking for reasoning models (e.g. deepseek-v4.1-flash) so
        # litellm gets content directly instead of None with reasoning.
        kwargs.setdefault("extra_body", {})["chat_template_kwargs"] = {"enable_thinking": False}
        model.config.model_kwargs = kwargs

    agent_config = state["config"]["agent"]
    trajectory = version_root / "run" / "trajectory.json"
    agent_config = agent_config | {"output_path": trajectory, "step_limit": 100}

    # Use a lightweight coordinator that just records messages (no intervention).
    environment_config = state["config"]["environment"]
    plan = repo.resolve_restore_plan(source_checkpoint, verify=True)
    environment_config = environment_config | {"image": plan["base_contract"]["image_id"]}

    # Create a run directly (no intervention, no revision verification).
    # Use a simple approach: restore agent and run.
    started = time.time()
    status = "failed"
    result = {}
    error = None
    agent = None

    try:
        # Fork a NEW branch from the source checkpoint (clean, no stale runs),
        # then start a run with the SAME revision (no intervention needed).
        # The agent-framework patch is active via PYTHONPATH, model endpoint
        # override is on the live object.
        source_revision_id = repo.get_checkpoint(source_checkpoint)["revision_id"]
        task_id = baseline.get("checkpoint_task_id", head_record["task_id"])
        attempt_name = args.version + "-" + str(int(time.time()))
        # Create a minimal batch (required by fork), then fork a clean branch.
        spec = {"source": source_checkpoint, "baseline_revision_id": source_revision_id,
                "candidate_revision_id": source_revision_id}
        batch_id = repo.create_batch(attempt_name, spec)
        branch_id = repo.fork(source_checkpoint, attempt_name, batch_id, task_id)
        run = repo.start_run(
            branch_id,
            source_revision_id,
            digest(state["config"]),
            intervention_id=None,
            tail_policy="discard-in-isolated-clone",
        )
        coordinator = TreeCoordinator(repo, run, every=1)
        agent = coordinator.restore_agent(model, agent_overrides={"output_path": trajectory, "step_limit": 100})
        result = agent.continue_run()
        agent.save(trajectory)
        status = result.get("exit_status") or "completed"
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        status = type(exc).__name__
    finally:
        if agent is not None:
            agent.save(trajectory)
            # Export patch from the container.
            try:
                patch_result = subprocess.run(
                    [agent.env.config.executable, "exec", agent.env.container_id,
                     "bash", "-lc", "git diff --binary"],
                    capture_output=True, timeout=90,
                )
                if patch_result.returncode == 0:
                    (version_root / "run" / "patch.diff").write_bytes(patch_result.stdout)
            except Exception:
                pass
        try:
            coordinator.close("failed" if error else "completed",
                               {"source_checkpoint_id": source_checkpoint, "agent_exit_status": status})
        except Exception:
            pass

    summary = {
        "instance_id": args.instance,
        "version": args.version,
        "status": status,
        "error": error,
        "source_step_id": args.source_step,
        "source_checkpoint_id": source_checkpoint,
        "trajectory": str(trajectory),
        "patch": str(version_root / "run" / "patch.diff"),
        "continuation_calls": (agent.n_calls - state["n_calls"]) if agent else 0,
        "result": {"exit_status": result.get("exit_status"), "submission_chars": len(result.get("submission", ""))},
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (version_root / "run" / "run-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
