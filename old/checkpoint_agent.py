#!/usr/bin/env python3
"""Incremental image checkpoints for a ReAct coding agent."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(os.environ.get("AGENT_CHECKPOINT_HOME", Path.home() / ".agent-checkpoint"))
TASKS = ROOT / "tasks"
REGISTRY = ROOT / "registry.json"
EVENTS = ROOT / "events.jsonl"


def run(argv, *, check=True, capture=True, stdin=None):
    p = subprocess.run(argv, text=True, input=stdin,
                       stdout=subprocess.PIPE if capture else None,
                       stderr=subprocess.PIPE if capture else None)
    if check and p.returncode:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(argv)}\n{p.stderr or ''}")
    return p


def docker(*args, **kwargs):
    return run(["docker", *args], **kwargs)


def safe_name(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", value).strip("-")


def task_dir(task):
    return TASKS / safe_name(task)


def read_meta(task):
    path = task_dir(task) / "task.json"
    if not path.exists():
        raise RuntimeError(f"unknown task {task!r}; run init first")
    return json.loads(path.read_text())


def write_json_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, path)


def append_event(kind, task, **data):
    ROOT.mkdir(parents=True, exist_ok=True)
    event = {"timestamp": int(time.time()), "kind": kind, "task": task, **data}
    with EVENTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def image_size(image):
    p = docker("image", "inspect", image, "--format", "{{.Size}}", check=False)
    return int(p.stdout.strip()) if p.returncode == 0 and p.stdout.strip().isdigit() else None


def branch_descriptor(meta):
    fork = meta.get("forked_from") or None
    return {
        "branch_id": meta["task"],
        "root_task": (fork.get("task") if fork and fork.get("task") else meta["task"]),
        "forked_from": fork,
        "base_image": meta["base_image"],
        "image_repo": meta["image_repo"],
        "container": meta["container"],
        "head_step": meta["latest_step"],
        "head_image": meta["latest_image"],
        "created_at": meta["created_at"],
        "updated_at": int(time.time()),
    }


def parent_node_for(meta, step):
    fork = meta.get("forked_from") or {}
    fork_step = fork.get("step")
    if fork.get("task") and step == int(fork_step) + 1:
        return f"{fork['task']}:{int(fork_step):04d}"
    if step > 0:
        return f"{meta['task']}:{step - 1:04d}"
    return None


def update_registry(meta, record=None, event_kind=None):
    registry = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {
        "schema_version": 1, "updated_at": 0, "branches": {}, "checkpoints": {},
    }
    branch = branch_descriptor(meta)
    registry["branches"][meta["task"]] = branch
    write_json_atomic(task_dir(meta["task"]) / "branch.json", branch)
    if record is not None:
        step = int(record["step"])
        node_id = f"{meta['task']}:{step:04d}"
        parent_node = record.get("parent_node") or parent_node_for(meta, step)
        node = {
            "node_id": node_id,
            "branch_id": meta["task"],
            "step": step,
            "image": record["image"],
            "image_id": record.get("image_id"),
            "parent_node": parent_node,
            "parent_image": record.get("parent_image"),
            "timestamp": record.get("timestamp"),
            "layer_size_bytes": record.get("layer_size_bytes"),
            "virtual_size_bytes": record.get("virtual_size_bytes"),
            "thought": record.get("thought"),
            "action": record.get("action"),
        }
        registry["checkpoints"][node_id] = node
    registry["updated_at"] = int(time.time())
    write_json_atomic(REGISTRY, registry)
    if event_kind:
        append_event(event_kind, meta["task"], step=meta["latest_step"],
                     image=meta["latest_image"], forked_from=meta.get("forked_from"))


def image_exists(image):
    return docker("image", "inspect", image, check=False).returncode == 0


def container_exists(name):
    return docker("container", "inspect", name, check=False).returncode == 0


def container_running(name):
    p = docker("inspect", "-f", "{{.State.Running}}", name, check=False)
    return p.returncode == 0 and p.stdout.strip() == "true"


def copy_harness(container):
    source = Path(__file__).resolve().parent
    docker("exec", container, "mkdir", "-p", "/opt/checkpoint-agent")
    for filename in ("checkpoint_agent.py", "react_agent.py", "README.md"):
        docker("cp", str(source / filename), f"{container}:/opt/checkpoint-agent/{filename}")


def api_metadata():
    secret_names = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "DEEPSEEK_API_KEY")
    secrets = {}
    for name in secret_names:
        if os.environ.get(name):
            secrets[name] = hashlib.sha256(os.environ[name].encode()).hexdigest()[:12]
    anthropic = bool(os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY"))
    return {
        "provider": os.environ.get("AGENT_API_PROVIDER", "anthropic" if anthropic else "openai-compatible"),
        "base_url": (os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com") if anthropic
                     else os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")),
        "model": (os.environ.get("ANTHROPIC_MODEL", "manual") if anthropic
                  else os.environ.get("AGENT_MODEL", "manual")),
        "credential_fingerprints": secrets,
        "note": "Secret values are deliberately excluded; inject them when resuming.",
    }


def exec_shell(container, command, check=True):
    return docker("exec", "-w", "/app", container, "sh", "-lc", command, check=check)


def snapshot(task, thought, action, observation, *, db_dump_cmd=None):
    meta = read_meta(task)
    container = meta["container"]
    if not container_running(container):
        raise RuntimeError(f"container {container} is not running")
    step = meta["latest_step"] + 1
    copy_harness(container)
    record = {
        "step": step, "timestamp": int(time.time()), "thought": thought,
        "action": action, "observation": observation, "api": api_metadata(),
    }
    payload = json.dumps(record, ensure_ascii=False)
    docker("exec", container, "mkdir", "-p", "/opt/checkpoint-agent/state", "/opt/checkpoint-agent/db")
    # stdin avoids shell quoting and keeps arbitrary model text safe.
    docker("exec", "-i", container, "sh", "-c",
           "cat >> /opt/checkpoint-agent/state/trajectory.jsonl", stdin=payload + "\n")
    docker("exec", "-i", container, "sh", "-c",
           "cat > /opt/checkpoint-agent/state/api.json", stdin=json.dumps(api_metadata(), indent=2) + "\n")
    if db_dump_cmd:
        p = exec_shell(container, db_dump_cmd, check=False)
        if p.returncode:
            raise RuntimeError(f"database dump failed; snapshot aborted: {p.stderr}")
        docker("exec", "-i", container, "sh", "-c",
               f"cat > /opt/checkpoint-agent/db/step-{step:04d}.dump", stdin=p.stdout)
        record["database_dump"] = f"/opt/checkpoint-agent/db/step-{step:04d}.dump"
    repo = meta["image_repo"]
    image = f"{repo}:step-{step:04d}"
    labels = [
        "--change", f"LABEL checkpoint.task={task}",
        "--change", f"LABEL checkpoint.step={step}",
        "--change", f"LABEL checkpoint.parent={meta['latest_image']}",
    ]
    docker("commit", *labels, container, image)
    inspect = json.loads(docker("image", "inspect", image).stdout)[0]
    parent_image = meta["latest_image"]
    parent_size = image_size(parent_image)
    virtual_size = int(inspect["Size"])
    record.update({"image": image, "image_id": inspect["Id"], "parent_image": parent_image,
                   "parent_node": parent_node_for(meta, step),
                   "virtual_size_bytes": virtual_size,
                   "layer_size_bytes": max(0, virtual_size - parent_size) if parent_size is not None else None})
    write_json_atomic(task_dir(task) / "steps" / f"{step:04d}.json", record)
    meta.update({"latest_step": step, "latest_image": image})
    write_json_atomic(task_dir(task) / "task.json", meta)
    update_registry(meta, record, "step")
    # Advance the live container onto the image we just committed. Without
    # this, repeatedly committing the original container creates sibling
    # images that each duplicate the entire cumulative writable layer.
    # Recreating it makes the next commit a true child delta of this step.
    docker("rm", "-f", container)
    docker("run", "-d", "--name", container, "--workdir", "/app", image,
           "tail", "-f", "/dev/null")
    print(json.dumps(record, indent=2, ensure_ascii=False))


def cmd_init(a):
    TASKS.mkdir(parents=True, exist_ok=True)
    task = safe_name(a.task)
    path = task_dir(task)
    if path.exists() and not a.force:
        raise RuntimeError(f"task {task!r} already exists")
    if not image_exists(a.image):
        raise RuntimeError(f"base image not found: {a.image}")
    container = f"agent-cp-{task}"
    if container_exists(container):
        if not a.force:
            raise RuntimeError(f"container already exists: {container}")
        docker("rm", "-f", container)
    docker("run", "-d", "--name", container, "--workdir", "/app", a.image, "tail", "-f", "/dev/null")
    copy_harness(container)
    image_repo = a.image_repo or f"agent-checkpoint/{task}"
    meta = {"task": task, "base_image": a.image, "image_repo": image_repo,
            "container": container, "latest_step": -1, "latest_image": a.image,
            "created_at": int(time.time())}
    if path.exists():
        shutil.rmtree(path)
    write_json_atomic(path / "task.json", meta)
    update_registry(meta, event_kind="init")
    snapshot(task, "Initialize task and capture harness", {"tool": "init"}, "Task container initialized")


def cmd_exec(a):
    meta = read_meta(a.task)
    p = exec_shell(meta["container"], a.command, check=False)
    observation = (p.stdout or "") + (p.stderr or "")
    action = {"tool": "cmd", "command": a.command, "exit_code": p.returncode}
    snapshot(a.task, a.thought, action, observation[-a.max_output:], db_dump_cmd=a.db_dump_cmd)
    if observation:
        print(observation, end="" if observation.endswith("\n") else "\n", file=sys.stderr)


def cmd_restore(a):
    meta = read_meta(a.task)
    step_path = task_dir(a.task) / "steps" / f"{a.step:04d}.json"
    if not step_path.exists():
        raise RuntimeError(f"step does not exist: {a.step}")
    image = json.loads(step_path.read_text())["image"]
    old = meta["container"]
    restored = a.name or f"agent-cp-{safe_name(a.task)}-restored-{a.step:04d}"
    if container_exists(restored):
        raise RuntimeError(f"container already exists: {restored}")
    docker("run", "-d", "--name", restored, "--workdir", "/app", image, "tail", "-f", "/dev/null")
    if a.activate:
        # Rewinding creates a new image namespace. Preserve the abandoned
        # future manifests, so continuing from an old breakpoint is a fork,
        # never a destructive overwrite of the original timeline.
        if a.step < meta["latest_step"]:
            fork_id = f"resume-{a.step:04d}-{int(time.time())}"
            archive = task_dir(a.task) / "branches" / fork_id
            archive.mkdir(parents=True, exist_ok=True)
            write_json_atomic(archive / "task.json", meta)
            for n in range(a.step + 1, meta["latest_step"] + 1):
                source = task_dir(a.task) / "steps" / f"{n:04d}.json"
                if source.exists():
                    shutil.copy2(source, archive / source.name)
                    source.unlink()
            meta["image_repo"] = f"{meta['image_repo']}-{fork_id}"
            meta["forked_from"] = {"step": a.step, "image": image, "archive": str(archive)}
        if container_exists(old):
            docker("stop", old, check=False)
        meta.update({"container": restored, "latest_step": a.step, "latest_image": image})
        write_json_atomic(task_dir(a.task) / "task.json", meta)
        update_registry(meta, event_kind="restore")
    print(json.dumps({"container": restored, "image": image, "activated": a.activate}, indent=2))


def cmd_fork(a):
    """Create an independent execution branch from any checkpointed step."""
    source = read_meta(a.task)
    target = safe_name(a.new_task)
    if target == safe_name(a.task):
        raise RuntimeError("new task name must differ from source task")
    target_path = task_dir(target)
    if target_path.exists():
        raise RuntimeError(f"target task already exists: {target}")
    step_path = task_dir(a.task) / "steps" / f"{a.step:04d}.json"
    if not step_path.exists():
        raise RuntimeError(f"step does not exist on active timeline: {a.step}")
    step_record = json.loads(step_path.read_text())
    image = step_record["image"]
    if not image_exists(image):
        raise RuntimeError(f"checkpoint image is missing: {image}")
    container = a.name or f"agent-cp-{target}"
    if container_exists(container):
        raise RuntimeError(f"container already exists: {container}")
    docker("run", "-d", "--name", container, "--workdir", "/app", image,
           "tail", "-f", "/dev/null")
    meta = {
        "task": target,
        "base_image": source["base_image"],
        "image_repo": a.image_repo or f"agent-checkpoint/{target}",
        "container": container,
        "latest_step": a.step,
        "latest_image": image,
        "created_at": int(time.time()),
        "forked_from": {"task": source["task"], "step": a.step, "image": image},
    }
    write_json_atomic(target_path / "task.json", meta)
    # Copy the immutable ancestry manifests for inspection. New steps are
    # written only under the target task and use its own image repository.
    for n in range(0, a.step + 1):
        old = task_dir(a.task) / "steps" / f"{n:04d}.json"
        if old.exists():
            dest = target_path / "steps" / old.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old, dest)
    update_registry(meta, event_kind="fork")
    print(json.dumps({"task": target, "container": container,
                      "checkpoint_step": a.step, "checkpoint_image": image,
                      "source_task": source["task"]}, indent=2))


def cmd_status(a):
    meta = read_meta(a.task)
    steps = sorted((task_dir(a.task) / "steps").glob("*.json"))
    meta["running"] = container_running(meta["container"])
    meta["steps"] = [json.loads(x.read_text()) for x in steps]
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_graph(a):
    if not REGISTRY.exists():
        raise RuntimeError("registry does not exist; run reindex")
    registry = json.loads(REGISTRY.read_text())
    if a.task:
        branch = registry["branches"].get(a.task)
        if not branch:
            raise RuntimeError(f"unknown branch: {a.task}")
        nodes = [n for n in registry["checkpoints"].values() if n["branch_id"] == a.task]
        print(json.dumps({"schema_version": registry["schema_version"], "branch": branch,
                          "checkpoints": sorted(nodes, key=lambda n: n["step"])},
                         indent=2, ensure_ascii=False))
    else:
        print(json.dumps(registry, indent=2, ensure_ascii=False))


def cmd_reindex(a):
    registry = {"schema_version": 1, "updated_at": int(time.time()),
                "branches": {}, "checkpoints": {}}
    write_json_atomic(REGISTRY, registry)
    count = 0
    for meta_path in sorted(TASKS.glob("*/task.json")):
        meta = json.loads(meta_path.read_text())
        update_registry(meta)
        fork_step = (meta.get("forked_from") or {}).get("step", -1)
        for step_path in sorted((meta_path.parent / "steps").glob("*.json")):
            record = json.loads(step_path.read_text())
            # Copied ancestry in a fork belongs to its source branch. Index
            # only checkpoints actually produced on this branch.
            if meta.get("forked_from", {}).get("task") and int(record["step"]) <= int(fork_step):
                continue
            record.setdefault("parent_node", parent_node_for(meta, int(record["step"])))
            record.setdefault("virtual_size_bytes", image_size(record["image"]))
            parent_size = image_size(record.get("parent_image", ""))
            if record.get("layer_size_bytes") is None and record.get("virtual_size_bytes") is not None:
                record["layer_size_bytes"] = max(0, record["virtual_size_bytes"] - parent_size) if parent_size is not None else None
            update_registry(meta, record)
            count += 1
    append_event("reindex", "_system", branches=len(json.loads(REGISTRY.read_text())["branches"]), checkpoints=count)
    print(json.dumps({"registry": str(REGISTRY), "branches": len(json.loads(REGISTRY.read_text())["branches"]),
                      "checkpoints": count}, indent=2))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("init"); q.add_argument("--task", required=True); q.add_argument("--image", required=True)
    q.add_argument("--image-repo"); q.add_argument("--force", action="store_true"); q.set_defaults(fn=cmd_init)
    q = sub.add_parser("exec"); q.add_argument("--task", required=True); q.add_argument("--thought", required=True)
    q.add_argument("--command", required=True); q.add_argument("--db-dump-cmd"); q.add_argument("--max-output", type=int, default=20000); q.set_defaults(fn=cmd_exec)
    q = sub.add_parser("restore"); q.add_argument("--task", required=True); q.add_argument("--step", type=int, required=True)
    q.add_argument("--name"); q.add_argument("--activate", action="store_true"); q.set_defaults(fn=cmd_restore)
    q = sub.add_parser("fork"); q.add_argument("--task", required=True); q.add_argument("--step", type=int, required=True)
    q.add_argument("--new-task", required=True); q.add_argument("--name"); q.add_argument("--image-repo"); q.set_defaults(fn=cmd_fork)
    q = sub.add_parser("status"); q.add_argument("--task", required=True); q.set_defaults(fn=cmd_status)
    q = sub.add_parser("graph"); q.add_argument("--task"); q.set_defaults(fn=cmd_graph)
    q = sub.add_parser("reindex"); q.set_defaults(fn=cmd_reindex)
    return p


if __name__ == "__main__":
    try:
        args = parser().parse_args(); args.fn(args)
    except (RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr); raise SystemExit(1)
