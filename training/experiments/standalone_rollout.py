"""Standalone rollout: create a Docker container directly from the SWE-bench
image, load baseline trajectory messages (truncated to before the suspicious
step), run the patched agent, export patch. Bypasses the checkpoint framework
entirely — no intervention/revision/run database records.

Usage:
  export BINGXING_TOKEN=... BINGXING_URL=... BINGXING_MODEL=...
  python experiments/standalone_rollout.py --root ... --instance <task> \
    --version <ver> --source-step 3 --framework-source ...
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
    parser.add_argument("--source-step", type=int, default=3)
    parser.add_argument("--framework-source", type=Path, required=True)
    parser.add_argument("--step-limit", type=int, default=50)
    args = parser.parse_args()

    task_root = args.root / "tasks" / args.instance
    version_root = task_root / "repairs" / args.version
    run_dir = version_root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Load baseline trajectory to get messages + config + image.
    baseline_traj = json.loads((task_root / "baseline" / "trajectory.json").read_text(encoding="utf-8"))
    baseline_summary = json.loads((task_root / "baseline" / "run-summary.json").read_text(encoding="utf-8"))
    messages = baseline_traj.get("messages", [])
    agent_config = baseline_traj.get("info", {}).get("config", {}).get("agent", {})

    # Truncate messages to before the source step (find the boundary).
    # Each step = 1 assistant + 1 tool message pair. Keep messages up to source_step.
    # The source_step is the decision cursor — keep messages before it.
    step = 0
    cutoff = len(messages)
    for i, msg in enumerate(messages):
        if msg.get("role") == "assistant":
            step += 1
            if step >= args.source_step:
                cutoff = i
                break
    truncated = messages[:cutoff]
    print(f"truncated {len(messages)} -> {len(truncated)} messages (before step {args.source_step})", flush=True)

    # Determine the Docker image for this instance.
    image = f"ghcr.io/epoch-research/swe-bench.eval.x86_64.{args.instance}:latest"

    # Start a Docker container.
    container_name = f"standalone-{args.instance}-{args.version}-{int(time.time())}"
    print(f"starting container {container_name} from {image}", flush=True)
    subprocess.run(["docker", "run", "-d", "--rm", "--name", container_name, image,
                    "sleep", "infinity"], check=True)
    print("container started", flush=True)

    # Set up sys.path for patched framework.
    fw_src = str(version_root / "agent-framework" / "src")
    core_src = str(args.framework_source / "src")
    training = str(args.root / "training")
    for p in [fw_src, core_src, training]:
        if p not in sys.path:
            sys.path.insert(0, p)

    from minisweagent.agents.default import DefaultAgent, AgentConfig
    from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig
    from minisweagent.models.litellm_model import LitellmModel, LitellmModelConfig

    # Create model with BAAI endpoint.
    model_name = os.environ.get("BINGXING_MODEL", "deepseek-v4.1-flash")
    if "/" not in model_name:
        model_name = "openai/" + model_name
    api_base = os.environ.get("BINGXING_URL", "").rstrip("/").removesuffix("/chat/completions")
    api_key = os.environ.get("BINGXING_TOKEN", "")
    model = LitellmModel(config_class=LitellmModelConfig, model_name=model_name,
                         model_kwargs={"api_base": api_base, "api_key": api_key,
                                       "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                                       "drop_params": True})

    # Create Docker environment pointing to the container.
    env = DockerEnvironment(config_class=DockerEnvironmentConfig,
                            container_id=container_name)

    # Create agent with baseline config + overrides.
    config_kwargs = {k: v for k, v in agent_config.items()
                     if k in AgentConfig.model_fields}
    config_kwargs["step_limit"] = args.step_limit
    config_kwargs["output_path"] = run_dir / "trajectory.json"
    agent = DefaultAgent(model, env, **config_kwargs)
    agent.messages = truncated
    agent._at_decision_boundary = True

    # Run.
    trajectory_path = run_dir / "trajectory.json"
    started = time.time()
    status = "failed"
    error = None
    result = {}
    try:
        result = agent.continue_run()
        agent.save(trajectory_path)
        status = result.get("exit_status") or "completed"
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        status = type(exc).__name__
        try:
            agent.save(trajectory_path)
        except Exception:
            pass
    finally:
        # Export patch.
        try:
            patch = subprocess.run(
                ["docker", "exec", container_name, "bash", "-lc", "git diff --binary"],
                capture_output=True, timeout=90)
            if patch.returncode == 0:
                (run_dir / "patch.diff").write_bytes(patch.stdout)
        except Exception:
            pass
        # Stop container.
        subprocess.run(["docker", "stop", container_name], capture_output=True, timeout=30)

    summary = {
        "instance_id": args.instance,
        "version": args.version,
        "status": status,
        "error": error,
        "source_step_id": args.source_step,
        "truncated_messages": len(truncated),
        "continuation_calls": agent.n_calls,
        "result": {"exit_status": result.get("exit_status"), "submission_chars": len(result.get("submission", ""))},
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (run_dir / "run-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
