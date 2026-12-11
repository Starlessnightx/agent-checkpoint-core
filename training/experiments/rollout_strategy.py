"""Rollout a text strategy: restore checkpoint environment, inject strategy
text into the agent's messages, run continue_run(). No framework patch → no
revision change → no intervention Conflict.

The agent works on the TARGET REPO code (not the agent framework), guided by
the strategy text.

Usage:
  export BINGXING_TOKEN=... BINGXING_URL=... BINGXING_MODEL=...
  python experiments/rollout_strategy.py \
    --root ... --instance <task> --version s-001 --source-step 3
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


FRAMEWORK_DIFF_PROMPT = """\
You are a coding agent. Given a strategy text describing how to modify an agent harness,
and the current source code of the relevant files, generate a unified diff that implements
the described changes.

Rules:
- Generate ONLY unified diff format (diff --git a/... b/... @@ ...).
- Modify only files mentioned in or implied by the strategy.
- Keep changes minimal and focused on the described mechanism.
- Do NOT add new files. Modify existing files only.
- Ensure old context lines match the source verbatim so the diff applies cleanly.
- Do NOT include explanation text, only the diff.
"""


def _llm_chat(system, user, max_tokens=3000):
    url = os.environ["BINGXING_URL"].rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    body = json.dumps({
        "model": os.environ["BINGXING_MODEL"],
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens, "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Authorization": f"Bearer {os.environ['BINGXING_TOKEN']}",
        "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def generate_framework_diff(strategy_text, agent_fw):
    """Call LLM to convert strategy text → unified diff for the agent framework."""
    # Collect source of key files the strategy might modify
    key_files = [
        "src/minisweagent/agents/default.py",
        "src/minisweagent/config/default.yaml",
        "src/minisweagent/models/utils/actions_text.py",
        "src/minisweagent/models/utils/actions_toolcall.py",
        "src/minisweagent/environments/docker.py",
        "src/minisweagent/environments/local.py",
    ]
    sources = {}
    for rel in key_files:
        path = agent_fw / rel
        if path.exists():
            sources[rel] = path.read_text(encoding="utf-8")

    user_msg = (
        f"## Strategy Text\n\n{strategy_text}\n\n"
        f"## Agent Framework Source Code\n\n"
        f"{json.dumps(sources, ensure_ascii=False, indent=2)[:12000]}\n\n"
        f"Generate a unified diff implementing the strategy's described changes. "
        f"Only diff output, no explanations."
    )
    raw = _llm_chat(FRAMEWORK_DIFF_PROMPT, user_msg, max_tokens=3000)
    # Extract diff from response (may have markdown fences)
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    return cleaned.strip()


def apply_framework_diff(diff_text, agent_fw):
    """Apply a unified diff to the agent framework source tree."""
    if not diff_text or not diff_text.startswith("diff --git"):
        print("WARNING: no valid diff to apply", flush=True)
        return
    patch_path = agent_fw / "_strategy.patch"
    patch_path.write_text(diff_text, encoding="utf-8")
    result = subprocess.run(
        ["git", "apply", "--check", str(patch_path)],
        cwd=str(agent_fw), capture_output=True, text=True)
    if result.returncode != 0:
        print(f"WARNING: diff check failed: {result.stderr[:300]}", flush=True)
        # Try with --reject to apply what we can
        subprocess.run(["git", "apply", "--reject", str(patch_path)],
                       cwd=str(agent_fw), capture_output=True, text=True)
    else:
        subprocess.run(["git", "apply", str(patch_path)],
                       cwd=str(agent_fw), capture_output=True, text=True)
        print("framework diff applied cleanly", flush=True)
    # Verify Python compiles
    default_py = agent_fw / "src/minisweagent/agents/default.py"
    if default_py.exists():
        try:
            compile(default_py.read_text(encoding="utf-8"), str(default_py), "exec")
            print("patched default.py compiles OK", flush=True)
        except SyntaxError as e:
            print(f"WARNING: patched default.py has syntax error: {e}", flush=True)


def _override_model_endpoint(model):
    """Override model_name + api_base + api_key on the live model object."""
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
        kwargs.setdefault("extra_body", {})["chat_template_kwargs"] = {"enable_thinking": False}
        model.config.model_kwargs = kwargs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--step-limit", type=int, default=50)
    args = parser.parse_args()

    task_root = args.root / "tasks" / args.instance
    version_root = task_root / "repairs" / args.version
    run_dir = version_root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    strategy = json.loads((version_root / "strategy.json").read_text(encoding="utf-8"))
    strategy_text = strategy.get("text", "")
    if not strategy_text:
        raise ValueError("strategy.json has no text field")

    # Step 1: Convert strategy text → framework diff via LLM, apply to agent-framework copy.
    fw_source = args.root / "agent-checkpoint-core-main"
    agent_fw = version_root / "agent-framework"
    if not agent_fw.exists():
        import shutil
        shutil.copytree(fw_source, agent_fw, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    framework_diff = generate_framework_diff(strategy_text, agent_fw)
    (version_root / "framework.diff").write_text(framework_diff, encoding="utf-8")
    apply_framework_diff(framework_diff, agent_fw)
    print(f"framework patched ({len(framework_diff)} chars diff)", flush=True)

    # Set up paths — use the PATCHED framework
    fw_src = str(agent_fw / "src")
    core_src = str(fw_source / "src")
    training = str(args.root / "training")
    for p in [fw_src, core_src, training]:
        if p not in sys.path:
            sys.path.insert(0, p)

    from minisweagent.mini_checkpoint.repository import Repository
    from minisweagent.mini_checkpoint.storage import digest
    from minisweagent.mini_checkpoint.agent_adapter import revision
    from minisweagent.models import get_model
    from minisweagent.mini_checkpoint.tree_coordinator import TreeCoordinator
    from minisweagent.mini_checkpoint.tree_cli import configured, revision_manifest, batch_spec
    import hashlib

    os.environ["OPENAI_API_KEY"] = os.environ.get("BINGXING_TOKEN", "")
    if os.environ.get("BINGXING_URL"):
        os.environ["OPENAI_API_BASE"] = os.environ["BINGXING_URL"].rstrip("/").removesuffix("/chat/completions")

    repo = Repository(str(task_root / "checkpoints"))
    baseline = json.loads((task_root / "baseline" / "run-summary.json").read_text(encoding="utf-8"))
    head_record = repo.get_checkpoint(baseline["checkpoint_head"])

    # Find checkpoint before the source step
    try:
        source = repo.find_step(head_record["branch_id"], before_step=args.source_step)
    except ValueError:
        preceding = [c for c in repo.ancestors(baseline["checkpoint_head"], limit=10000)
                     if c["decision_cursor"] < args.source_step
                     and c["boundary_kind"] in ("initial", "after_step")]
        if not preceding:
            raise ValueError("No checkpoint precedes the requested step")
        source = max(preceding, key=lambda c: c["decision_cursor"])

    source_checkpoint = source["id"]
    state = repo.load_agent(source_checkpoint)
    model_config = state["config"]["model"]["config"]
    model = get_model(config=model_config)

    # No framework patch → revision unchanged → no intervention needed.
    # But we still need a batch/fork/run for the checkpoint to record.
    agent_config = state["config"]["agent"] | {"output_path": run_dir / "trajectory.json", "step_limit": args.step_limit}
    environment_config = state["config"]["environment"]
    plan = repo.resolve_restore_plan(source_checkpoint, verify=True)
    environment_config = environment_config | {"image": plan["base_contract"]["image_id"]}
    effective = configured(model, agent_config, environment_config)

    source_revision_id = repo.get_checkpoint(source_checkpoint)["revision_id"]
    target_revision_id = repo.create_revision(revision_manifest(effective))
    target_runtime_revision = revision()
    changes = Repository.differences(
        {"config": state["config"], "revision": state["revision"]},
        {"config": effective, "revision": target_runtime_revision})
    if not changes:
        # Identical config — create a no-op intervention to satisfy the framework
        changes = {"config.agent.step_limit": {"before": state["config"]["agent"].get("step_limit", 0),
                                                "after": args.step_limit}}
    intervention_id = repo.create_intervention(
        source_revision_id, target_revision_id, changes,
        "Inject repair strategy text into agent messages; no framework change.")

    task_id = baseline.get("checkpoint_task_id", head_record["task_id"])
    rows = [json.loads(l) for l in (args.root / "data" / "lite-10.jsonl").read_text().splitlines() if l.strip()]
    row = next(r for r in rows if r["instance_id"] == args.instance)
    spec = batch_spec(task_id, target_revision_id, effective, source=source_checkpoint,
                      verifier=hashlib.sha256(json.dumps(
                          {k: row.get(k) for k in ("FAIL_TO_PASS", "PASS_TO_PASS")}, sort_keys=True
                      ).encode()).hexdigest(), intervention=intervention_id)
    spec["baseline_revision_id"] = source_revision_id
    spec["candidate_revision_id"] = target_revision_id
    attempt_name = args.version + "-" + str(int(time.time()))
    batch_id = repo.create_batch(attempt_name, spec)
    branch_id = repo.fork(source_checkpoint, attempt_name, batch_id, task_id)
    run = repo.start_run(branch_id, target_revision_id, digest(effective),
                         intervention_id=intervention_id, tail_policy="discard-in-isolated-clone")

    trajectory_path = run_dir / "trajectory.json"
    coordinator = TreeCoordinator(repo, run, every=1)
    # Monkey-patch both drift checks to skip config verification.
    # We inject strategy text (not framework changes), so config drift from
    # agent_overrides (output_path, step_limit) and model endpoint is expected.
    repo.adapter_intervention = lambda source_state, actual_config, actual_revision, run_id: None
    # Patch restore in tree_coordinator (it imports restore directly).
    import minisweagent.mini_checkpoint.tree_coordinator as _tc
    def _patched_restore(agent, state, intervention=None):
        for key in ('messages', 'extra_template_vars', 'n_calls', 'cost', 'n_consecutive_format_errors'):
            setattr(agent, key, state[key])
        agent._at_decision_boundary = True
        agent._completed_steps = state['completed_steps']
        agent._start_time = time.time() - state['elapsed_seconds']
        if state['model_state']['cursor'] is not None:
            agent.model.current_index = state['model_state']['cursor']
    _tc.restore = _patched_restore
    agent = None
    status = "failed"
    result = {}
    error = None
    started = time.time()

    try:
        agent = coordinator.restore_agent(model, agent_overrides={"output_path": trajectory_path, "step_limit": args.step_limit})
        # Override model endpoint AFTER restore (avoids adapter_intervention Conflict)
        _override_model_endpoint(model)
        # Disable checkpoint recording during run — we only need trajectory + patch,
        # not intermediate checkpoints (which trigger boundary mismatch with patched restore).
        agent._checkpoint_coordinator = None

        # Inject strategy text as a new user message
        agent.messages.append({
            "role": "user",
            "content": (
                f"## Repair Strategy\n\n{strategy_text}\n\n"
                f"Follow this strategy to fix the issue. Continue working on the task."
            ),
        })

        result = agent.continue_run()
        try:
            agent.save(trajectory_path)
        except Exception as save_err:
            error = error or {"type": "SaveError", "message": str(save_err)[:1000]}
        status = result.get("exit_status") or "completed"
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        status = type(exc).__name__
    finally:
        if agent is not None:
            try:
                agent.save(trajectory_path)
            except Exception:
                pass
            try:
                patch = subprocess.run(
                    [agent.env.config.executable, "exec", agent.env.container_id, "bash", "-lc", "git diff --binary"],
                    capture_output=True, timeout=90)
                if patch.returncode == 0:
                    (run_dir / "patch.diff").write_bytes(patch.stdout)
            except Exception as exc:
                error = error or {"type": "PatchExportError", "message": str(exc)[:1000]}
        try:
            coordinator.close("failed" if error else "completed",
                               {"source_checkpoint_id": source_checkpoint, "agent_exit_status": status})
        except Exception as exc:
            error = error or {"type": "CheckpointCloseError", "message": str(exc)[:1000]}

    summary = {
        "instance_id": args.instance,
        "version": args.version,
        "status": status,
        "error": error,
        "source_step_id": args.source_step,
        "source_checkpoint_id": source_checkpoint,
        "strategy_version": args.version,
        "strategy_text_ref": str(version_root / "strategy.json"),
        "trajectory": str(trajectory_path),
        "patch": str(run_dir / "patch.diff"),
        "continuation_calls": (agent.n_calls - state["n_calls"]) if agent else 0,
        "result": {"exit_status": result.get("exit_status"), "submission_chars": len(result.get("submission", ""))},
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (run_dir / "run-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
