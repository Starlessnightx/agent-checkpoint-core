"""Run exact and workspace-context forks against a real Harbor verifier."""

import os
from pathlib import Path
from shutil import copytree

import pytest

from minisweagent.evolver.analysis import analyze, read, save
from minisweagent.evolver.workflow import run_round
from minisweagent.mini_checkpoint.harbor_runner import run
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.models.test_models import make_output


@pytest.mark.skipif(not os.getenv("MINI_EVOLVER_DOCKER_IMAGE"), reason="Explicit local Docker image required")
def test_evolver_restores_both_modes_and_validates_candidate(tmp_path: Path) -> None:
    pytest.importorskip("harbor")
    root = tmp_path
    task = root / "task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    image = os.environ["MINI_EVOLVER_DOCKER_IMAGE"]
    (task / "instruction.md").write_text("Write the expected answer to /app/result and submit. Preserve the progress file.")
    (task / "environment/Dockerfile").write_text(f"FROM {image}\nWORKDIR /app\n")
    (task / "tests/Dockerfile").write_text(f"FROM {image}\nCOPY . /tests/\n")
    (task / "tests/test.sh").write_text("""#!/bin/bash
mkdir -p /logs/verifier
if [ "$(cat /app/result)" = answer ] && [ "$(cat /app/progress)" = prefix ]; then
    echo '{"reward":1,"target_retest":1,"progress":1,"regression":1}' > /logs/verifier/reward.json
else
    echo '{"reward":0,"target_retest":0,"progress":0,"regression":0}' > /logs/verifier/reward.json
fi
""")
    (task / "task.toml").write_text("""version = "1.0"
artifacts = ["/app/"]
[agent]
timeout_sec = 300
[environment]
cpus = 1
memory_mb = 4096
network_mode = "no-network"
[verifier]
environment_mode = "separate"
timeout_sec = 60
[verifier.environment]
network_mode = "no-network"
""")
    settings = {
        "agent": {"system_template": "Use bash.", "instance_template": "{{ task }}", "cost_limit": 0},
        "model": {"model_class": "minisweagent.models.test_models.DeterministicModel", "outputs": [
            make_output("Progress", [{"command": "test -f /app/progress || printf prefix > /app/progress"}]),
            make_output("Fault", [{"command": "test -f /app/normal || { printf 'temporary failure\\n'; false; }"}]),
            make_output("Retest", [{"command": "test \"$(cat /app/progress)\" = prefix && printf answer > /app/result"}]),
            make_output("Submit", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}]),
        ]},
        "environment": {"image": image, "cwd": "/app", "run_args": ["--rm", "--cpus=1", "--memory=4g", "--network=none"]},
    }
    save(root/"original.json",settings)
    store=root/"store"
    source=run(task=task,store=store,output=root/"source",config=root/"original.json")
    assert source["status"]=="completed", source
    raw=Path(source["trajectory"])
    analyze(raw,root/"analysis")
    save(root/"proposal.json",dict(mechanism="fixture-fault",signal="command_error",trigger="temporary failure",
                                  reminder="Verify progress before completing.",expected_behavior="Progress remains intact."))
    normal = root / "normal"
    copytree(task, normal)
    with (normal / "environment/Dockerfile").open("a") as out:
        out.write("RUN touch /app/normal\n")
    save(root/"bank.json", [dict(mechanism="fixture-fault",kind="normal",task="normal",full_config="original.json",store="store")])
    for mode in (False, True):
        name="context" if mode else "exact"
        result=run_round(analysis=root/"analysis",trajectory=raw,store=store,source_checkpoint=source["checkpoint_id"],
                  task=task,output=root/name,proposal=root/"proposal.json",full_config=root/"original.json" if not mode else None,
                  workspace_context=mode, case_bank=None if mode else root/"bank.json")
        assert result["effect"]["activation"]=="observed",result
        assert result["effect"]["resume_mode"]==("workspace_context" if mode else "exact"),result
        assert result["effect"]["mechanism"]=="target_retest_passed",result
        assert result["review"]["decision"]=="KEEP",result
        assert result["accepted"] == (not mode), result
        if not mode:
            control=result["effect"]["related_cases"][0]["effect"]
            assert control["rewards"]["reward"]==1 and control["activation"]=="unobserved", result
    repo = Repository(store)
    result = read(root / "context" / "fork" / "checkpoint-evaluation.json")
    points = repo.ancestors(result["checkpoint_id"])
    initial = next(node for node in points if node["boundary_kind"] == "initial")
    assert any(path.endswith("/progress") for path in repo.environment(initial["id"]))
    messages = repo.load_agent(initial["id"])["messages"]
    assert any("historical evidence" in str(message["content"]) for message in messages)


def test_effect_preserves_local_repair_when_task_fails_and_reports_recurrence() -> None:
    from minisweagent.evolver.workflow import describe, effect, reflect

    patch = describe(dict(mechanism="fixture", signal="command_error", trigger="temporary failure",
                          reminder="Check progress.", expected_behavior="Retest"))
    marker = patch["marker"]
    messages = [
        message
        for index in range(2)
        for message in [
            make_output(f"attempt {index}", [{"command": "false"}]),
            dict(role="user", extra={"returncode": 1},
                 content=f"temporary failure\n{marker} Check progress."),
        ]
    ]
    report = dict(status="completed", score={"rewards": {"reward": 0, "target_retest": 1, "progress": 1},
                                            "error_type": None},
                  evaluation_id="verifier-evidence", verifier_digest="verifier", new_model_calls=2)
    evidence = effect(report, {"messages": messages}, patch, 0)
    assert evidence["activation_step_ids"] == [1, 2]
    assert evidence["recurring_trigger_step_ids"] == [2]
    assert evidence["mechanism"] == "target_retest_passed"
    assert evidence["progress"] == "advanced"
    assert evidence["rewards"]["reward"] == 0
    assert reflect(evidence, patch, False)["decision"] == "REVISE"


def test_timeout_policy_evidence_and_related_case_ranking(tmp_path: Path) -> None:
    from minisweagent.evolver.workflow import describe, effect, related_cases

    patch = describe(dict(mechanism="Shell timeout", signal="command_error", trigger="timeout",
                          reminder="Retest.", expected_behavior="Recovered", hook="timeout_recovery",
                          policy={"command": "sleep 3", "initial_seconds": 1, "retry_seconds": 4}))
    with pytest.raises(ValueError, match="read-only"):
        describe(patch | {"policy": patch["policy"] | {"command": "sleep 3; echo invalid"}})
    messages = [
        make_output("target", [{"command": "sleep 3"}]),
        dict(role="user", content="", extra={"returncode": 0, "timeout_recovery": {
            "command": "sleep 3",
            "attempts": [{"deadline_seconds": 1, "returncode": 124},
                         {"deadline_seconds": 4, "returncode": 0}],
        }}),
        make_output("produce output", [{"command": "echo answer > /app/result"}]),
        dict(role="user", content="", extra={"returncode": 0}),
    ]
    report = dict(status="completed", score={"rewards": {"reward": 0}, "error_type": None},
                  evaluation_id="id", verifier_digest="digest", new_model_calls=2)
    observed = effect(report, {"messages": messages}, patch, 0)
    assert observed["activation_step_ids"] == [1]
    assert observed["mechanism"] == "target_retest_passed"
    assert observed["progress"] == "successful_write_observed"
    assert observed["rewards"] == {"reward": 0}
    bank = tmp_path / "cases.json"
    save(bank, [
        dict(mechanism="进程超时", task="matching", kind="failure", signal="command_error"),
        dict(mechanism="Shell timeout", task="reserved", kind="normal", signal="command_error", split="holdout"),
        dict(mechanism="module missing", task="unrelated", kind="failure", signal="command_error"),
    ])
    assert [case["task"] for case in related_cases(bank, "Shell timeout", tmp_path, "command_error")] == ["matching"]
