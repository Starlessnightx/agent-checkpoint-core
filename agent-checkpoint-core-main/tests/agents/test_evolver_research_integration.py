"""Opt-in end-to-end test with real Harbor and deterministic local model endpoints."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from minisweagent.evolver.analysis import analyze, read, save
from minisweagent.evolver.dataset import export_feedback
from minisweagent.evolver.experiment import run_experiment
from minisweagent.mini_checkpoint.harbor_runner import run


@pytest.mark.skipif(not os.getenv("MINI_EVOLVER_DOCKER_IMAGE"), reason="Explicit local Docker image required")
def test_reflector_revision_improves_paired_and_full_harbor_outcomes(tmp_path: Path) -> None:
    pytest.importorskip("harbor")
    root = tmp_path
    image = os.environ["MINI_EVOLVER_DOCKER_IMAGE"]
    task = root / "revision-task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text("Write answer to /app/result and preserve progress.")
    (task / "environment/Dockerfile").write_text(f"FROM {image}\nWORKDIR /app\n")
    (task / "tests/Dockerfile").write_text(f"FROM {image}\nCOPY . /tests/\n")
    (task / "task.toml").write_text('version = "1.0"\nartifacts = ["/app/"]\n[agent]\ntimeout_sec = 300\n[environment]\ncpus = 1\nmemory_mb = 4096\nnetwork_mode = "no-network"\n[verifier]\nenvironment_mode = "separate"\ntimeout_sec = 60\n[verifier.environment]\nnetwork_mode = "no-network"\n')
    (task / "tests/test.sh").write_text('#!/bin/bash\nmkdir -p /logs/verifier\nif [ "$(cat /app/result)" = answer ] && [ "$(cat /app/progress)" = prefix ]; then\n    echo \'{"reward":1,"target_retest":1,"progress":1,"regression":1}\' > /logs/verifier/reward.json\nelse\n    echo \'{"reward":0,"target_retest":0,"progress":0,"regression":0}\' > /logs/verifier/reward.json\nfi\n')

    def patch(trigger):
        return dict(mechanism="temporary fault",signal="command_error",trigger=trigger,reminder="Use scoped recovery now.",
                    expected_behavior="Executor uses the verified recovery path.")

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages=req["messages"]
            system=str(messages[0]["content"])
            if req["model"]=="local-evolver":
                if "Proposer Type B" in system:
                    context = json.loads(messages[1]["content"])
                    assert context["reflection"]["decision"] == "REVISE"
                    assert context["current_candidate"]["patch"]["trigger"] == "incorrect missing trigger"
                    result = patch("temporary failure") | {"hypothesis": "Match the actual failure", "regression_risks": []}
                else:
                    context = json.loads(messages[1]["content"])
                    if context["paired_evidence"].get("outcome", {}).get("reward_delta", 0) > 0:
                        result=dict(decision="KEEP",reason="Recovery branch passed.",revision_instruction="")
                    else:
                        result=dict(decision="REVISE",reason="The reminder did not activate.",
                                    revision_instruction="Match the observed temporary failure and request scoped recovery.")
                msg=dict(role="assistant",content=json.dumps(result))
            else:
                calls=sum(m["role"]=="assistant" for m in messages)
                commands=["printf prefix > /app/progress","printf 'temporary failure\\n'; false",
                          "printf "+("answer" if "Use scoped recovery now." in str(messages) else "incorrect")+" > /app/result",
                          "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]
                msg=dict(role="assistant",content=None,tool_calls=[dict(id=f"call-{calls}",type="function",
                    function=dict(name="bash",arguments=json.dumps({"command":commands[calls]})))])
            payload=json.dumps(dict(id="integration",object="chat.completion",created=1,model=req["model"],
                                    choices=[dict(index=0,finish_reason="stop",message=msg)],
                                    usage=dict(prompt_tokens=20,completion_tokens=5,total_tokens=25))).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1",0),Server) as server:
        Thread(target=server.serve_forever,daemon=True).start()
        url=f"http://127.0.0.1:{server.server_port}/v1"
        os.environ.update(MINI_EVOLVER_BASE_URL=url, MINI_EVOLVER_MODEL="local-evolver",
                          MINI_EVOLVER_TEST_EXECUTOR="test-fixture-key")
        config = {
            "agent": {"system_template": "Use bash.", "instance_template": "{{ task }}", "cost_limit": 0},
            "environment": {"image": image, "cwd": "/app",
                            "run_args": ["--rm", "--cpus=1", "--memory=4g", "--network=none"]},
        }
        config["model"]={"model_class":"minisweagent.mini_checkpoint.model.HTTPChatModel",
                         "model_name":"local-executor","cost_tracking":"ignore_errors",
                         "model_kwargs":{"api_base":url,"api_key_env":"MINI_EVOLVER_TEST_EXECUTOR"}}
        original=root/"original.json"
        save(original,config)
        source=run(task=task,store=root/"store",output=root/"source",config=original)
        assert source["status"]=="completed" and source["score"]["rewards"]["reward"]==0,source
        trajectory=Path(source["trajectory"])
        analyze(trajectory,root/"analysis")
        save(root/"initial-patch.json",patch("incorrect missing trigger"))
        save(root/"tasks.json",[dict(task_id="repeated-failure",task=str(task),store=str(root/"store"),
                                     trajectory=str(trajectory),analysis=str(root/"analysis"),full_config=str(original),
                                     proposal=str(root/"initial-patch.json"),source_checkpoint=source["checkpoint_id"])])
        (root/"protocol.yaml").write_text("tasks_manifest: tasks.json\nfeedback_modes: [paired_structured]\nrepeats: 1\n")
        result=run_experiment(root/"protocol.yaml",root/"experiment")
        assert result["by_mode"]["paired_structured"]["mean_revision_gain"]==1,result
        trial = root / "experiment/trial-0001"
        first = read(trial / "round-001/paired-result.json")
        second = read(trial / "round-002/paired-result.json")
        assert first["validity"] == second["validity"] == "VALID"
        assert first["case"]["checkpoint_id"] == second["case"]["checkpoint_id"]
        assert first["case"]["candidate_version"] != second["case"]["candidate_version"]
        assert read(trial / "round-002/full-evaluation.json")["release_gate"] == "ACCEPT"
        assert second["case"]["baseline_version"] == first["case"]["candidate_version"]
        assert [call["role"] for call in read(trial / "round-002/role-interactions.json")] == ["proposer_b", "reflector"]
        save(root / "splits.json", {task.name: "train"})
        assert export_feedback(root / "experiment", root / "splits.json", root / "feedback")["files"]["d3"]["rows"] == 1
