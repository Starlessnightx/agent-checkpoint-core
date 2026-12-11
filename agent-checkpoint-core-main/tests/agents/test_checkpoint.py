import json

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.checkpoint import load_checkpoint
from minisweagent.environments.local import LocalEnvironment


class ScriptedModel:
    def __init__(self, commands):
        self.commands = iter(commands)

    def format_message(self, **kwargs):
        return kwargs

    def query(self, messages):
        return {"role": "assistant", "content": "", "extra": {"actions": [{"command": next(self.commands)}]}}

    def format_observation_messages(self, message, outputs, template_vars):
        return [{"role": "user", "content": str(outputs)}]

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {}


def make_agent(tmp_path, commands, checkpoint_dir=None):
    return DefaultAgent(
        ScriptedModel(commands), LocalEnvironment(cwd=str(tmp_path)), system_template="system",
        instance_template="{{ task }}", checkpoint_dir=checkpoint_dir,
    )


def test_resume_completed_step_without_replaying_commands(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    agent = make_agent(tmp_path, ["echo once >> result", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"], checkpoints)
    assert agent.run("task")["exit_status"] == "Submitted"
    files = sorted(checkpoints.glob("*.json"))
    assert [json.loads(p.read_text())["state"]["boundary"] for p in files] == ["initial", "step", "final"]
    resumed = make_agent(tmp_path, ["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])
    assert resumed.run(resume=files[1])["exit_status"] == "Submitted"
    assert (tmp_path / "result").read_text() == "once\n"
    assert resumed.n_calls == 2
    with pytest.raises(ValueError, match="resumable"):
        load_checkpoint(resumed, files[2])
    payload = json.loads(files[1].read_text())
    payload["state"]["n_calls"] = 99
    files[1].write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="integrity"):
        load_checkpoint(resumed, files[1])
