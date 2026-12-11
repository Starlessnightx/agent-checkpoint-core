import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from agent_repair_grpo.experiment_tree import PROTECTED_CHECKPOINT_PATHS, TaskArtifactTree
from minisweagent.evolver.candidate_repair import validate as validate_candidate
from minisweagent.evolver.prompts import PROPOSE_B, REFLECT
from minisweagent.evolver.schemas import Proposal, Reflection
from minisweagent.evolver.search_model import SearchModel
from minisweagent.evolver.source_patch import read_sources
from experiments.propose_lite10_repairs import normalize_patch_hunks


def base_url(value: str) -> str:
    return value.removesuffix("/chat/completions").rstrip("/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--framework-source", type=Path, required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--source-scope", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--parent-version", default="baseline")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    row = next(item for item in rows if item["instance_id"] == args.instance)
    task_root = args.root / "tasks" / args.instance
    parent_framework = args.framework_source if args.parent_version == "baseline" else task_root / "repairs" / args.parent_version / "agent-framework"
    analysis = task_root / "analysis" / "baseline"
    report = json.loads((analysis / "analysis_report.json").read_text())
    steps = json.loads((analysis / "steps.json").read_text())
    interaction_root = task_root / "evolver" / "role-interactions"
    sources = sorted(interaction_root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    source_record_path = next((p for p in sources if json.loads(p.read_text()).get("scope", "").startswith(f"{args.instance}:{args.source_scope}")), None)
    if source_record_path is None:
        raise FileNotFoundError(f"No audit record for {args.source_scope}")
    source_record = json.loads(source_record_path.read_text())
    source_proposal = json.loads(source_record["audit"][-1]["raw_response"])
    source_error = source_record["audit"][-1].get("format_error", {}).get("detail", "proposal was rejected by independent static validation")
    if source_proposal.get("hook") == "source_patch":
        try:
            prior_diff = normalize_patch_hunks(source_proposal["diff"], args.framework_source)
            with tempfile.TemporaryDirectory() as prior_tmp:
                prior_root = Path(prior_tmp)
                prior_file = prior_root / "src/minisweagent/agents/default.py"
                prior_file.parent.mkdir(parents=True)
                prior_file.write_text((args.framework_source / "src/minisweagent/agents/default.py").read_text())
                prior_patch = prior_root / "prior.diff"
                prior_patch.write_text(prior_diff)
                subprocess.run(["git", "apply", str(prior_patch)], cwd=prior_root, check=True)
                compile(prior_file.read_text(), str(prior_file), "exec")
        except Exception as error:
            source_error = f"Independent candidate apply/compile validation failed: {type(error).__name__}: {error}"
    prior_patch_text = source_proposal.get("diff", "")
    if "pending_cmds" in prior_patch_text and "pending_cmds.pop(0)" not in prior_patch_text:
        source_error = "Independent sequence review rejected the candidate: pending_cmds is never dequeued, so a tool result can be attributed to a later unexecuted test command; failed results leave the same stale queue. It also marks current-batch edits but never consumes current-batch test results before a later submit action."
    if (".get(\"extra\", {}).get(\"returncode\")" in prior_patch_text and ".get(\"returncode\")" not in prior_patch_text):
        source_error = "Independent runtime-contract review rejected the candidate: DockerEnvironment.execute returns returncode at the top level, not output.extra.returncode. format_toolcall_observation_messages requires synthetic outputs with top-level output, returncode, and exception_info; ready-made role/content/extra fields are ignored."
    if "self._has_edit" in prior_patch_text or "self._verified_after_edit" in prior_patch_text:
        source_error = "Checkpoint-resume review rejected added instance flags: DefaultAgent.serialize does not persist arbitrary _has_edit/_verified_after_edit fields, so a branch restored at suspicious step 7 would initialize both false even though the prior edit happened. Derive the gate from self.messages on every call."
    prior_run = task_root / "repairs" / args.source_scope / "run" / "run-summary.json"
    run_evidence = {}
    if prior_run.exists():
        run_evidence = json.loads(prior_run.read_text())
    trajectory_file = task_root / "repairs" / args.source_scope / "run" / "trajectory.json"
    observed = []
    if trajectory_file.exists():
        trajectory = json.loads(trajectory_file.read_text())
        for message in trajectory.get("messages", []):
            if message.get("role") == "assistant":
                for action in message.get("extra", {}).get("actions", []):
                    command = action.get("command", "") if isinstance(action, dict) else str(action)
                    if any(token in command.lower() for token in ("pytest", "patch.txt", "git diff", "--deselect", "complete_task_and_submit")):
                        observed.append(command[:700])
    evidence_index = {
        "E1": "The previous candidate failed independent apply/compile/sequence/runtime-contract/checkpoint-resume validation: " + source_error,
        "E2": "In actual mini-swe-agent trajectories, each model response has role=assistant and extra.actions contains the command strings; the corresponding execution result has role=tool and extra.returncode. Test invocations are in assistant action commands, not tool output content. The baseline suspicious step 7 changed one line in astropy/modeling/separable.py but tested only test_separable.py (11 tests), missing broader astropy/modeling regressions. DockerEnvironment._check_finished raises Submitted inside env.execute on successful submission, so the submission action must be guarded before execution.",
        "E3": "Observed prior candidate run summary: " + json.dumps({k: run_evidence.get(k) for k in ("status", "continuation_calls", "result", "elapsed_seconds")}, ensure_ascii=False) + "; recent assistant commands: " + json.dumps(observed[-12:], ensure_ascii=False) + ". The previous execute_actions gate falsely treated git diff ... > patch.txt as a source edit because it matched the word patch; it also accepted broad pytest pipelines whose outer shell returncode was 0 while pytest printed FAILED/ERROR or inner EXIT: 1, and accepted --deselect exclusions. Do not claim excluded tests are pre-existing without an untouched baseline run.",
    }
    reflection_context = {
        "task": row["problem_statement"],
        "current_candidate": source_proposal,
        "validation_evidence": evidence_index,
        "analysis_report": {"suspicious_steps": report.get("suspicious_steps", [])[:2]},
        "available_evidence_refs": sorted(evidence_index),
    }
    os.environ["MINI_EVOLVER_API_KEY"] = os.environ["BINGXING_TOKEN"]
    reflector = SearchModel(interaction_root, {
        "model": os.environ["BINGXING_MODEL"],
        "base_url": base_url(os.environ["BINGXING_URL"]),
    }, retries=2, maximum=100, timeout=180)

    def validate_reflection(value: dict) -> dict:
        result = Reflection.model_validate(value)
        result.check_evidence(set(evidence_index))
        if result.decision != "REVISE":
            raise ValueError("The previous proposal failed the runtime validator; Reflector must issue REVISE")
        return result.model_dump(mode="json")

    reflection = reflector.scope(f"{args.instance}:{args.version}:reflection")(
        "reflection", "reflector", REFLECT, reflection_context, validate_reflection
    )

    package_file = "src/minisweagent/agents/default.py"
    default_source = (parent_framework / package_file).read_text()
    suspicious = [
        step for step in steps if step.get("step_id") in {
            sid for item in report.get("suspicious_steps", [])[:2]
            for sid in [item.get("source_step_id"), *item.get("evidence_step_ids", [])]
        }
    ]
    slim_steps = [{
        "step_id": step.get("step_id"),
        "assistant_text": step.get("assistant_text", "")[:500],
        "commands": [call.get("command", "")[:300] for call in step.get("tool_calls", [])[:3]],
        "observations": [obs.get("summary", obs.get("text", ""))[:500] for obs in step.get("observations", [])[:3]],
    } for step in suspicious]
    output_contract = Proposal.model_json_schema()
    for field in ("mechanism", "signal", "expected_behavior"):
        output_contract["properties"][field]["maxLength"] = 900
    payload = {
        "task": row["problem_statement"],
        "analysis_report": {"suspicious_steps": report.get("suspicious_steps", [])[:2]},
        "suspicious_step_evidence": slim_steps,
        "parent": {"files": [package_file], "excerpts": {package_file: default_source}},
        "current_candidate": source_proposal,
        "reflection": reflection,
        "revision_instruction": reflection.get("revision_instruction", ""),
        "validation_evidence": evidence_index,
        "output_contract": output_contract,
    }
    prompt = (PROPOSE_B +
        " Implement the Reflector revision in one source_patch to src/minisweagent/agents/default.py. "
        "Modify only the existing DefaultAgent.execute_actions method, with one unified diff hunk and no imports/helpers. "
        "Ground the change in suspicious step 7: after editing astropy/modeling/separable.py, the baseline ran only test_separable.py (11 tests), so regressions in other astropy/modeling tests were not checked. "
        "Do not count report generation, git diff, patch export, git status, or writing patch.txt as source edits; never use the generic word patch as an edit detector. Count only commands that actually modify tracked source files (for example apply_patch, sed -i, or redirection into a source file). Before executing a submission action containing COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT, require a successful broad command covering astropy/modeling/tests (for example python -m pytest astropy/modeling/tests), after the most recent source-edit action. "
        "A broad test passes only when its paired tool result has top-level returncode 0, output includes a successful pytest summary with zero failed/error tests, and output contains no FAILED, ERROR, inner EXIT: 1, --deselect, or --ignore. Do not let shell pipelines mask pytest status; recommend set -o pipefail or capture pytest status explicitly. A successful narrow test or excluded-test run never satisfies the submit gate. Implement this exact state update. For prior history, initialize pending_cmds=[]; on each role=assistant message append each extra.actions command; on each role=tool message, pop exactly one command with pending_cmds.pop(0), even if returncode is nonzero. When a paired command is a file edit, set has_edit=True and verified_after_edit=False; when it is a broad test command containing astropy/modeling/tests and its paired tool returncode is 0 after an edit, set verified_after_edit=True. Then process the current actions one by one in order: an edit resets verified_after_edit before execution; block submission before env.execute only when has_edit and not verified_after_edit; after an executed broad test, set verified_after_edit from that exact output returncode before examining the next action. Do not pre-scan unexecuted current actions. Actual history roles are assistant and tool, not observation. DockerEnvironment.execute returns a dict with top-level output and top-level returncode (not nested under extra). Synthetic outputs passed to format_observation_messages must have top-level output, returncode=1, and exception_info; do not pass a preformatted role/content/extra message. Modify only execute_actions; do not add or change __init__ state fields because checkpoint resume restores history but does not persist arbitrary instance attributes. Recompute gate state from self.messages every call. Keep mechanism, signal, expected_behavior each under 1000 characters. "
        "Block submission before self.env.execute when the post-edit broad test is absent or failed, using a synthetic failed tool output with a concise instruction. A check after self.env.execute is invalid because DockerEnvironment raises Submitted before returning. Do not modify checkpoint or environment implementation."
    )
    os.environ["MINI_EVOLVER_API_KEY"] = os.environ["BINGXING_TOKEN"]
    model = SearchModel(interaction_root, {
        "model": os.environ["BINGXING_MODEL"],
        "base_url": base_url(os.environ["BINGXING_URL"]),
    }, retries=2, maximum=100, timeout=180)
    version = args.version

    def validator(value: dict) -> dict:
        normalized = dict(value)
        for field in ("mechanism", "signal", "expected_behavior"):
            item = normalized.get(field)
            if isinstance(item, str) and len(item) > 1000:
                normalized[field] = item[:997] + "..."
        evidence = normalized.get("evidence")
        if isinstance(evidence, dict):
            evidence = dict(evidence)
            if "contains" not in evidence and isinstance(evidence.get("text"), str):
                evidence["contains"] = evidence.pop("text")
            if (evidence.get("role") not in {"user", "system", "assistant", "tool", "exit"}
                    or not isinstance(evidence.get("contains"), str)
                    or not 1 <= len(evidence["contains"]) <= 500):
                normalized.pop("evidence", None)
            else:
                normalized["evidence"] = evidence
        proposal = validate_candidate(normalized)
        if proposal.get("hook") != "source_patch":
            raise ValueError("A source_patch is required")
        changed = [line[6:] for line in proposal["diff"].splitlines() if line.startswith("+++ b/")]
        if changed != [package_file]:
            raise ValueError("Only DefaultAgent source may change")
        proposal["diff"] = normalize_patch_hunks(proposal["diff"], parent_framework)
        with tempfile.TemporaryDirectory() as temporary:
            staged = Path(temporary)
            target = staged / package_file
            target.parent.mkdir(parents=True)
            target.write_text(default_source)
            patch_path = staged / "candidate.diff"
            patch_path.write_text(proposal["diff"])
            subprocess.run(["git", "apply", str(patch_path)], cwd=staged, check=True)
            repaired = target.read_text()
        try:
            compile(repaired, package_file, "exec")
        except SyntaxError as error:
            raise ValueError(f"Candidate does not compile: {error.msg} at line {error.lineno}") from error
        start = repaired.index("    def execute_actions(")
        end = repaired.find("\\n    def ", start + 1)
        method = repaired[start:end if end >= 0 else len(repaired)]
        gate = method.find("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        execute = method.find("self.env.execute(action)")
        if gate < 0 or execute < 0 or gate > execute:
            raise ValueError("The guard must inspect the submission action before execution; a post-execution returncode check cannot work")
        if ("self.messages" not in method or "test" not in method.lower()
                or "returncode" not in method or "actions" not in method or "command" not in method):
            raise ValueError("The pre-execution gate must associate assistant action commands with successful tool returncodes")
        if 'get("role") == "observation"' in method or "get('role') == 'observation'" in method:
            raise ValueError("Actual execution results use role=tool; test command names must be read from assistant extra.actions")
        if "pending_cmds.pop(0)" not in method:
            raise ValueError("History pairing must dequeue exactly one action command for each tool result, including failures")
        if "for action in actions" not in method or "self.env.execute(action)" not in method:
            raise ValueError("Current-batch actions must be handled sequentially so successful tests can precede a submit in the same batch")
        if 'output.get("returncode")' not in method:
            raise ValueError("DockerEnvironment.execute returns its returncode at the top level")
        if '"output":' not in method or '"returncode": 1' not in method or '"exception_info":' not in method or '"role": "tool"' in method:
            raise ValueError("Synthetic outputs must use the output/returncode/exception_info result contract, not a preformatted message")
        original_start = default_source.index("    def execute_actions(")
        original_end = default_source.find("\n    def ", original_start + 1)
        repaired_start = repaired.index("    def execute_actions(")
        repaired_end = repaired.find("\n    def ", repaired_start + 1)
        if (default_source[:original_start] != repaired[:repaired_start]
                or default_source[original_end:] != repaired[repaired_end:]):
            raise ValueError("The repair must change execute_actions only; checkpoint resume cannot restore added instance state")
        return proposal

    proposal = model.scope(f"{args.instance}:{version}:revision")(
        "proposal:reflector_revision", "proposer_b", prompt, payload, validator
    )
    tree = TaskArtifactTree(args.root, args.instance, args.framework_source)
    target = tree.create_repair(version, args.parent_version, {
        "name": "verification_gate_refined",
        "focus": "Block submission before execution until a test passes after the latest edit",
        "source_version": args.source_scope,
        "parent_version": args.parent_version,
        "reflector": reflection,
        "proposal": proposal,
        "source_step_id": report["suspicious_steps"][0]["source_step_id"],
        "generation_status": "evolver_reflector_revision",
    })
    (target / "proposal.diff").write_text(proposal["diff"])
    subprocess.run(["git", "apply", "--check", str(target / "proposal.diff")],
                   cwd=target / "agent-framework", check=True)
    subprocess.run(["git", "apply", str(target / "proposal.diff")],
                   cwd=target / "agent-framework", check=True)
    tree.verify_checkpoint_framework(version)
    (target / "reflector.json").write_text(json.dumps(reflection, ensure_ascii=False, indent=2))
    print(json.dumps({"version": version, "path": str(target), "reflection": reflection,
                      "proposal_chars": len(proposal["diff"])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
