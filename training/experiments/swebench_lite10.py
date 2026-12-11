import argparse
import hashlib
import json
import os
import time
import subprocess
from pathlib import Path

from agent_repair_grpo.experiment_tree import TaskArtifactTree
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.mini_checkpoint.environment import DockerIO
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import digest
from minisweagent.mini_checkpoint.tree_cli import batch_spec, configured, revision_manifest
from minisweagent.mini_checkpoint.tree_coordinator import TreeCoordinator
from minisweagent.models import get_model


def api_base(url: str) -> str:
    return url.removesuffix("/chat/completions").rstrip("/")


def image_name(instance_id: str) -> str:
    return f"ghcr.io/epoch-research/swe-bench.eval.x86_64.{instance_id}"


def run_instance(row: dict, root: Path, framework_source: Path, step_limit: int) -> dict:
    instance_id = row["instance_id"]
    task_root = root / "tasks" / instance_id
    run_dir = task_root / "baseline"
    trajectory = run_dir / "trajectory.json"
    summary = run_dir / "run-summary.json"
    if summary.is_file():
        old = json.loads(summary.read_text())
        if old.get("status") in {"Submitted", "completed"} and (run_dir / "patch.diff").is_file() and (run_dir / "patch.diff").stat().st_size:
            return old

    config = get_config_from_spec("swebench.yaml")
    model_config = config["model"] | {
        "model_name": f"openai/{os.environ['BINGXING_MODEL']}",
        "model_kwargs": config["model"].get("model_kwargs", {})
        | {"api_base": api_base(os.environ["BINGXING_URL"]), "drop_params": True},
        "cost_tracking": "ignore_errors",
    }
    environment_config = config["environment"] | {
        "environment_class": "docker",
        "image": image_name(instance_id),
        "pull_timeout": 1800,
    }
    agent_config = config["agent"] | {
        "step_limit": step_limit,
        "cost_limit": 0,
        "output_path": trajectory,
    }
    TaskArtifactTree(root, instance_id, framework_source).initialize(row)
    started = time.time()
    model = get_model(config=model_config)
    effective = configured(model, agent_config, environment_config)
    repository = Repository(task_root / "checkpoints")
    task_id = repository.create_task(
        instance_id,
        "swe-bench-lite-test",
        hashlib.sha256(row["problem_statement"].encode()).hexdigest(),
        hashlib.sha256(json.dumps({k: row.get(k) for k in ("FAIL_TO_PASS", "PASS_TO_PASS")}, sort_keys=True).encode()).hexdigest(),
    )
    revision_id = repository.create_revision(revision_manifest(effective))
    batch_id = repository.create_batch("baseline", batch_spec(task_id, revision_id, effective))
    branch_id = repository.fork(None, "baseline", batch_id, task_id)
    attempt = repository.start_run(branch_id, revision_id, digest(effective))
    # Keep initial and terminal snapshots; skip per-step full-container exports.
    coordinator = TreeCoordinator(repository, attempt, every=step_limit + 1)
    environment = get_environment(environment_config)
    coordinator.own_environment(environment)
    agent = DefaultAgent(model, environment, **agent_config)
    agent._checkpoint_coordinator = coordinator
    status = "failed"
    try:
        result = agent.run(row["problem_statement"])
        status = "completed"
        record = {
            "instance_id": instance_id,
            "status": result.get("exit_status", ""),
            "steps": agent.n_calls,
            "submission_chars": len(result.get("submission", "")),
            "trajectory": str(trajectory),
            "checkpoint_store": str(task_root / "checkpoints"),
            "checkpoint_head": coordinator.parent,
            "checkpoint_count": len(repository.ancestors(coordinator.parent)) if coordinator.parent else 0,
            "checkpoint_verified": bool(repository.resolve_restore_plan(coordinator.parent, verify=True)["verified"]) if coordinator.parent else False,
            "checkpoint_run_id": attempt["id"],
            "captures": coordinator.events,
            "elapsed_seconds": round(time.time() - started, 3),
        }
    except Exception as exc:
        record = {
            "instance_id": instance_id,
            "status": type(exc).__name__,
            "error": str(exc),
            "steps": agent.n_calls,
            "trajectory": str(trajectory),
            "checkpoint_store": str(task_root / "checkpoints"),
            "checkpoint_head": coordinator.parent,
            "checkpoint_count": len(repository.ancestors(coordinator.parent)) if coordinator.parent else 0,
            "captures": coordinator.events,
            "elapsed_seconds": round(time.time() - started, 3),
        }
    finally:
        patch_result = subprocess.run([environment.config.executable, "exec", environment.container_id, "bash", "-lc", "git diff --binary"], capture_output=True, timeout=60)
        patch_path = run_dir / "patch.diff"
        patch_path.parent.mkdir(parents=True, exist_ok=True)
        if patch_result.returncode == 0:
            patch_path.write_bytes(patch_result.stdout)
        coordinator.close(status)
    summary.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.home() / "agent_checkpoint")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--framework-source", type=Path, default=Path.home() / "agent_checkpoint/agent-checkpoint-core-main")
    parser.add_argument("--instance", default="")
    parser.add_argument("--step-limit", type=int, default=30)
    args = parser.parse_args()
    missing = [name for name in ("BINGXING_URL", "BINGXING_TOKEN", "BINGXING_MODEL") if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")
    os.environ["OPENAI_API_KEY"] = os.environ["BINGXING_TOKEN"]

    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    if args.instance:
        rows = [row for row in rows if row["instance_id"] == args.instance]
    if not rows:
        raise ValueError("No matching instances")
    results = []
    for index, row in enumerate(rows, 1):
        print(f"[{index}/{len(rows)}] {row['instance_id']}", flush=True)
        results.append(run_instance(row, args.root, args.framework_source, args.step_limit))
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    output = args.root / "baseline-summary.json"
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(output)


if __name__ == "__main__":
    main()
