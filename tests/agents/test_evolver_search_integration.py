import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from typer.testing import CliRunner

from minisweagent.evolver.analysis import read, save
from minisweagent.evolver.cli import app
from minisweagent.evolver.search_controller import SearchController


@pytest.mark.skipif(not os.getenv("MINI_EVOLVER_DOCKER_IMAGE"), reason="Explicit local Docker image required")
def test_real_harbor_checkpoint_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("harbor")
    repo = Path(__file__).resolve().parents[2]
    root = tmp_path
    image = os.environ["MINI_EVOLVER_DOCKER_IMAGE"]
    files = {
        'environment/Dockerfile': 'FROM python:3.11-slim\nWORKDIR /app\n',
        'task.toml': 'version = "1.0"\nartifacts = ["/app/"]\n[agent]\ntimeout_sec = 300\n[environment]\ncpus = 1\nmemory_mb = 4096\nnetwork_mode = "no-network"\n[verifier]\nenvironment_mode = "separate"\ntimeout_sec = 60\n[verifier.environment]\nnetwork_mode = "no-network"\n',
        'tests/Dockerfile': 'FROM python:3.11-slim\nCOPY . /tests/\n',
        'tests/test.sh': '#!/bin/bash\nmkdir -p /logs/verifier\nif [ "$(cat /app/result)" = answer ] && [ "$(cat /app/progress)" = prefix ]; then\n    echo \'{"reward":1,"target_retest":1,"progress":1,"regression":1}\' > /logs/verifier/reward.json\nelse\n    echo \'{"reward":0,"target_retest":0,"progress":0,"regression":0}\' > /logs/verifier/reward.json\nfi\n',
    }
    manifest={}
    for split, names in {"exploration":["alpha","beta"],"validation":["dev"],"holdout":["test"]}.items():
        manifest[split]=[]
        for name in names:
            task=root/name
            (task / "environment").mkdir(parents=True)
            (task / "tests").mkdir()
            for filename, content in files.items():
                (task / filename).write_text(content.replace("python:3.11-slim", image))
            (task/"instruction.md").write_text(f"Case {name}: write answer to /app/result and preserve progress.")
            manifest[split].append({"task_id":name,"task":name})
    save(root/"tasks.json",manifest)

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages=req["messages"]
            if req["model"]=="evolver-search-fixture":
                system=messages[0]["content"]
                context=json.loads(messages[1]["content"])
                assert self.headers["Authorization"] == "Bearer fixture-evolver-key"
                assert req["temperature"] == 0 and req["response_format"] == {"type": "json_object"}
                if "discover_anchors" in system:
                    error=next((x for x in context["events"] if x["errors"]),None)
                    result={"anchors":[]} if error is None else {"anchors":[{
                        "observation_step_ids":[error["step"]],"intervention_step_id":error["step"],
                        "evidence_refs":[error["event_ref"]],"behavior_summary":"Temporary fault",
                        "mechanism_hypothesis":"Missing recovery hint","target_component":"tool_execution",
                        "improvement_goal":"success","expected_effect":"Recover and write the result","confidence":"high"}]}
                elif "group_anchors" in system:
                    result={"groups":[{"anchor_ids":[a["anchor_id"] for a in context["anchors"]],
                                      "mechanism":"Guide recovery from temporary failure","component":"tool_execution",
                                      "rationale":"Same observed command failure","controls":[]}]}
                elif "source_discovery" in system:
                    result={"opportunities":[{"hypothesis":"Remove redundant output","target_component":"observation",
                                              "expected_effect":"Reduce tokens","objective_metrics":["tokens"]}]}
                elif "match_anchors" in system:
                    result={"anchor_ids":[]}
                elif "Type A" in system:
                    result=dict(hook="observation_template",hypothesis="Prompt the observed recovery mechanism",
                                mechanism="scoped recovery",signal="command_error",trigger="temporary failure",
                                reminder="Use scoped recovery now.",expected_behavior="Verifier sees repaired answer",
                                regression_risks=["spurious hints"])
                elif "Reflector" in system:
                    assert len(context["task_deltas"])==2,context
                    result=dict(decision="KEEP",reason="Both target tasks recovered",evidence_refs=[next(iter(context["evidence_index"]))])
                else:
                    raise AssertionError(system)
                msg={"role":"assistant","content":json.dumps(result)}
            else:
                assert req["model"] == "local-executor"
                assert self.headers["Authorization"] == "Bearer fixture-test-key"
                number=sum(m["role"]=="assistant" for m in messages)
                cmds=["printf prefix > /app/progress","printf 'temporary failure\\n'; false",
                      "printf "+("answer" if "Use scoped recovery now." in str(messages) else "incorrect")+" > /app/result",
                      "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]
                msg=dict(role="assistant",content=None,tool_calls=[dict(id=f"call-{number}",type="function",
                    function=dict(name="bash",arguments=json.dumps({"command":cmds[number]})))])
            payload=json.dumps(dict(id="fixture",object="chat.completion",created=1,model=req["model"],
                                    choices=[dict(index=0,finish_reason="stop",message=msg)],
                                    usage=dict(prompt_tokens=20,completion_tokens=5,total_tokens=25))).encode()
            self.send_response(200)
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1",0),Endpoint) as server:
        Thread(target=server.serve_forever,daemon=True).start()
        url=f"http://127.0.0.1:{server.server_port}/v1"
        for key, value in {"MINI_EVOLVER_MODEL": "evolver-search-fixture", "MINI_EVOLVER_BASE_URL": url,
                           "MINI_EVOLVER_API_KEY": "fixture-evolver-key", "MINI_EVOLVER_ENABLE_TRAINING": "0",
                           "SEARCH_TEST_EXECUTOR_API_KEY": "fixture-test-key"}.items():
            monkeypatch.setenv(key, value)
        release = root / "old-release.json"
        save(release, {"endpoint": {"model": "old-local", "base_url": "http://localhost:9999/v1"}})
        monkeypatch.setenv("MINI_EVOLVER_RELEASE", str(release))
        config = {
            "agent": {"system_template": "Use bash.", "instance_template": "{{ task }}", "cost_limit": 0},
            "environment": {"image": image, "cwd": "/app", "run_args": ["--rm", "--cpus=1", "--memory=4g", "--network=none"]},
        }
        config["model"]={"model_class":"minisweagent.mini_checkpoint.model.HTTPChatModel",
                         "model_name":"local-executor","cost_tracking":"ignore_errors",
                         "model_kwargs":{"api_base":url,"api_key_env":"SEARCH_TEST_EXECUTOR_API_KEY"}}
        save(root/"original.json",config)
        save(root/"search.json",{"initial_harness":{"source":str(repo),"config":"original.json"},"task_manifest":"tasks.json",
             "evolution":{"max_evolution_rounds":1,"max_revisions_per_chain":0},
             "full_epoch":{"every_evolution_rounds":1,"validation_repeats":1,"max_epochs":2}})
        directory=root/"run"
        controller = SearchController(directory, root / "search.json")
        # Run the first durable epoch, then recreate the controller from its journal.
        controller.full_epoch(0, "initial")
        assert controller.protocol["endpoint"]["model"] == "evolver-search-fixture"
        assert controller.protocol["endpoint_policy"]["exact_weights_verified"] is False
        monkeypatch.setenv("MINI_EVOLVER_MODEL", "different")
        with pytest.raises(ValueError, match="Frozen Evolver endpoint changed"):
            SearchController(directory)
        monkeypatch.delenv("MINI_EVOLVER_MODEL")
        monkeypatch.delenv("MINI_EVOLVER_BASE_URL")
        resumed = CliRunner().invoke(app, ["search-resume", str(directory)])
        assert resumed.exit_code == 0, resumed.exception
        result = read(directory / "search-report.json")
        assert result["state"]["evolution_round"]==1,result
        assert result["holdout"]["release_gate"]=="ACCEPT",result["holdout"]
        assert SearchController(directory).run()==result
        group_path, = (directory / "jobs").glob("*/round-0/group-evaluation.json")
        group = read(group_path)
        assert group["task_deltas"] == {"alpha": 1, "beta": 1}
        assert len(group["valid_case_ids"]) == 2
        assert len({case["case"]["source_checkpoint_id"] for case in group["case_results"]}) == 2
        assert all(case["pair"]["case"]["restore_mode"] == "exact" and all(case["pair"]["checks"].values())
                   for case in group["case_results"])
        plans = [read(path)["evaluation_plan"] for path in (directory / "jobs").glob("*/proposal-job.json")]
        assert sorted(plans) == ["checkpoint_group", "fresh_required"]
        records = [read(path) for path in (directory / "role-interactions").glob("*.json")]
        operations = {record["operation"] for record in records}
        assert {"groups", "source_discovery", "match:0", "proposal", "reflection"} <= operations
        assert {"anchors:alpha:0", "anchors:beta:0"} <= operations
        assert {row["model_id"] for record in records for row in record["audit"]} == {"evolver-search-fixture"}
        assert "fixture-evolver-key" not in json.dumps(records)
