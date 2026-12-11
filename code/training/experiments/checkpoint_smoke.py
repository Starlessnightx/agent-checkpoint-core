import json
from pathlib import Path

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.mini_checkpoint.agent_adapter import effective_config
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import digest
from minisweagent.mini_checkpoint.tree_cli import batch_spec, revision_manifest
from minisweagent.mini_checkpoint.tree_coordinator import TreeCoordinator
from minisweagent.models.test_models import DeterministicModel, make_output


def main() -> None:
    root = Path.home() / "agent_checkpoint/smoke-checkpoint"
    if root.exists():
        raise FileExistsError(root)
    repository = Repository(root)
    outputs = [
        make_output("write", [{"command": "printf baseline > /tmp/state"}]),
        make_output("submit", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}]),
    ]
    environment = DockerEnvironment(image="agent-checkpoint/validation-1794379109:step-0000", cwd="/tmp")
    agent = DefaultAgent(DeterministicModel(outputs=outputs), environment, system_template="system",
                         instance_template="{{ task }}", cost_limit=0)
    config = effective_config(agent)
    revision = repository.create_revision(revision_manifest(config))
    task = repository.create_task("smoke", "v1", digest("task"), digest("verifier"))
    batch = repository.create_batch("baseline", batch_spec(task, revision, config))
    branch = repository.fork(None, "baseline", batch, task)
    run = repository.start_run(branch, revision, digest(config))
    coordinator = TreeCoordinator(repository, run)
    coordinator.own_environment(environment)
    agent._checkpoint_coordinator = coordinator
    agent.config.output_path = root / "baseline-trajectory.json"
    status = "failed"
    try:
        result = agent.run("task")
        status = "completed"
        head = coordinator.parent
    finally:
        coordinator.close(status)

    middle = next(row["id"] for row in repository.ancestors(head) if row["boundary_kind"] == "after_step")
    plan = repository.resolve_restore_plan(middle, verify=True)
    fork_batch = repository.create_batch("fork", batch_spec(task, revision, config, source=middle))
    fork = repository.fork(middle, "candidate", fork_batch, task)
    fork_run = repository.start_run(fork, revision, digest(config))
    restored_coordinator = TreeCoordinator(repository, fork_run)
    restored = restored_coordinator.restore_agent(DeterministicModel(outputs=outputs))
    restored_status = "failed"
    try:
        before = restored.env.execute({"command": "cat /tmp/state"})["output"]
        restored.env.execute({"command": "printf candidate > /tmp/state"})
        after = restored.env.execute({"command": "cat /tmp/state"})["output"]
        restored_status = "completed"
    finally:
        restored_coordinator.close(restored_status)
    report = {
        "baseline_status": result["exit_status"],
        "checkpoint_count": len(repository.ancestors(head)),
        "verified": plan["verified"],
        "restored_state": before,
        "candidate_state": after,
        "baseline_head": head,
        "fork_source": middle,
    }
    (root / "smoke-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
