import argparse
from dataclasses import asdict
import json
from pathlib import Path

from agent_repair_grpo.experiment_tree import TaskArtifactTree
from agent_repair_grpo.models import BreakpointSpec, CheckSpec, RepairTask, RolloutResult
from agent_repair_grpo.oracles import CheckRegistryOracle
from agent_repair_grpo.reward import BinaryRepairReward


EDIT_MARKERS=("sed -i","apply_patch","write_file","create_file","edit_file","update_file","str_replace")
EXCLUDED_TEST_FLAGS=("--deselect","--ignore"," -k "," --ignore-glob")


def paired_actions(messages):
    pending=[]
    pairs=[]
    for index,message in enumerate(messages):
        if message.get("role")=="assistant":
            for action in message.get("extra",{}).get("actions",[]) or []:
                pending.append((index, action.get("command","") if isinstance(action,dict) else ""))
        elif message.get("role")=="tool" and pending:
            action_index,command=pending.pop(0)
            pairs.append({"assistant_index":action_index,"tool_index":index,"command":command,
                          "returncode":message.get("extra",{}).get("returncode"),
                          "content":message.get("content","")})
    return pairs


def broad_test_success(item, marker):
    command=item["command"]
    if not marker or "pytest" not in command or marker not in command:
        return False
    # A test-file target is narrow; excluded tests are not full verification.
    tail=command.split(marker,1)[1].lstrip()
    if tail.startswith(".py") or "/test_" in tail or "test_*.py" in tail:
        return False
    if any(flag in command for flag in EXCLUDED_TEST_FLAGS):
        return False
    content=item.get("content","")
    upper=content.upper()
    if any(token in upper for token in ("FAILED ","ERRORS ","PYTEST EXIT CODE: 1","EXIT: 1","EXIT CODE: 1")):
        return False
    return item.get("returncode")==0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--instance",required=True)
    parser.add_argument("--version",required=True)
    parser.add_argument("--source-step",type=int,required=True)
    parser.add_argument("--broad-test-marker",default=None)
    parser.add_argument("--framework-source",type=Path,required=True)
    args=parser.parse_args()

    task_root=args.root/"tasks"/args.instance
    version_root=task_root/"repairs"/args.version
    summary=json.loads((version_root/"run"/"run-summary.json").read_text())
    trajectory_path=version_root/"run"/"trajectory.json"
    trajectory=json.loads(trajectory_path.read_text())
    messages=trajectory.get("messages",[])
    pairs=paired_actions(messages)
    last_edit=-1
    for p in pairs:
        if any(marker in p["command"] for marker in EDIT_MARKERS):
            last_edit=p["assistant_index"]
    official_path=version_root/"run"/"official-evaluation"/"report.json"
    official=json.loads(official_path.read_text()).get(args.instance,{}) if official_path.exists() else {}
    task_completed=official.get("resolved")
    # Auto-derive a broad-test marker from the official FAIL_TO_PASS test path
    # (directory of the first failing-then-passing test) when none is supplied,
    # so scoring does not require a hand-picked per-task marker.
    marker=args.broad_test_marker
    if marker is None:
        ftp=official.get("tests_status",{}).get("FAIL_TO_PASS",{}).get("success",[]) or []
        if ftp:
            head=str(ftp[0]).split("::")[0]
            marker=head.rsplit("/",1)[0] if "/" in head else head
    successful_broad=[p for p in pairs if marker and p["assistant_index"]>last_edit and broad_test_success(p,marker)]
    submission_attempts=[p for p in pairs if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in p["command"]]
    # A blocked attempt is the intended guard behavior, not a premature completed submission.
    premature_submit=task_completed and not any(
        test["assistant_index"] < p["assistant_index"] for test in successful_broad
        for p in submission_attempts
    )
    actual_submission_count=1 if task_completed else 0

    source_step_reached=bool(summary.get("continuation_calls",0)>0)
    broad_passed=bool(successful_broad)
    metrics={
        "breakpoint_reached":source_step_reached,
        "broad_test_passed_after_latest_edit":broad_passed,
        "submission_before_verified_broad_test":premature_submit,
        "task_completed":task_completed,
        "successful_broad_test_count":len(successful_broad),
        "broad_test_attempts":[{"command":p["command"][:800],"returncode":p["returncode"],
                                "assistant_index":p["assistant_index"],"tool_index":p["tool_index"],
                                "passed":broad_test_success(p,marker)}
                               for p in pairs if marker and marker in p["command"]],
        "submission_attempt_count":len(submission_attempts),
        "actual_submission_count":actual_submission_count,
        "last_edit_assistant_index":last_edit,
        "continuation_calls":summary.get("continuation_calls",0),
        "run_exit_status":summary.get("status"),
        "task_evaluation_status": "evaluated" if task_completed is not None else "pending_official_tests",
        "checkpoint_verified":summary.get("checkpoint_verified",False),
    }
    specs=lambda key:[CheckSpec("metric_truthy",{"key":key})]
    breakpoint=BreakpointSpec(
        breakpoint_id=f"{args.instance}:step-{args.source_step}",
        checkpoint_path=summary.get("source_checkpoint_id",""),
        reach_checks=specs("breakpoint_reached"),
        success_checks=specs("broad_test_passed_after_latest_edit"),
        forbidden_checks=specs("submission_before_verified_broad_test"),
    )
    task=RepairTask(
        task_id=args.instance,
        prompt="Resolve the suspicious trajectory node by running a successful broad affected test suite after the latest source edit; then complete the SWE-bench task.",
        source_code_path=str(version_root/"agent-framework"),
        breakpoint=breakpoint,
        task_checks=specs("task_completed"),
        max_steps=max(int(trajectory.get("info",{}).get("config",{}).get("agent",{}).get("step_limit",100))-6,1),
        metadata={"source_step_id":args.source_step,"broad_test_marker":marker},
    )
    # A candidate whose own agent code crashed (e.g. NameError/AttributeError/
    # ValueError) is a failed attempt, not an unevaluated sample: score it as
    # invalid (reward 0) rather than None. Only runs that completed but have no
    # official verifier result are "not evaluated" (reward None).
    run_status=str(summary.get("status") or "")
    candidate_crashed=run_status not in ("Submitted","completed","evaluated") and summary.get("error") is not None
    # Errors whose name marks a harness/agent-code defect rather than infrastructure.
    crash_types=("NameError","AttributeError","ValueError","TypeError","ImportError",
                 "SyntaxError","KeyError","IndexError","ZeroDivisionError","UnboundLocalError")
    candidate_crashed=candidate_crashed or run_status in crash_types
    rollout=RolloutResult(
        task_id=args.instance,
        strategy_id=args.version,
        steps=int(summary.get("continuation_calls",0)),
        trajectory=[{"event":"agent_action","command":p["command"],"returncode":p["returncode"]} for p in pairs],
        final_state={"status":summary.get("status"),"patch":summary.get("patch"),"metrics":metrics},
        modified_code_path=str(version_root/"run"/"patch.diff"),
        valid=not candidate_crashed,
        error=(summary.get("error") or {}).get("message") if candidate_crashed and isinstance(summary.get("error"),dict) else (run_status if candidate_crashed else None),
        metrics=metrics,
    )
    reward=BinaryRepairReward(CheckRegistryOracle()).score(task,rollout)
    result=reward.to_dict()
    if candidate_crashed:
        eval_status, eligible, official = "candidate_crashed", True, task_completed
    elif task_completed is not None:
        eval_status, eligible, official = "evaluated", True, task_completed
    else:
        eval_status, eligible, official = "not_evaluated", False, None
    result.update({"evaluation_status":eval_status,
                   "eligible":eligible,
                   "official_task_completed":official,
                   "candidate_crashed":candidate_crashed,
                   "metrics":metrics,
                   "trajectory":str(trajectory_path),"patch":str(version_root/"run"/"patch.diff")})
    (version_root/"evaluation.json").write_text(json.dumps({"task":asdict(task),"strategy":json.loads((version_root/"strategy.json").read_text()),
                                                              "rollout":rollout.to_dict(),"reward":result},ensure_ascii=False,indent=2))
    # Register in version-tree if not present (strategy-text strategies may skip it).
    try:
        tree=TaskArtifactTree(args.root,args.instance,args.framework_source)
        tree.record_result(args.version,result,status=eval_status)
    except (KeyError, ValueError):
        pass  # version not in tree or no agent-framework — just write reward directly
    (version_root/"run"/"reward.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    (version_root/"reward.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
