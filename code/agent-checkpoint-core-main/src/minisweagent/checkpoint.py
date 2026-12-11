"""Atomic, integrity-checked agent state checkpoints at completed step boundaries.

Environment files and external processes are deliberately outside this snapshot.
"""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from uuid import uuid4


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def identity(agent):
    def name(obj):
        return f"{type(obj).__module__}.{type(obj).__qualname__}"

    return {
        "agent": name(agent),
        "model": name(agent.model),
        "model_name": getattr(getattr(agent.model, "config", None), "model_name", None),
        "environment": name(agent.env),
        "cwd": str(Path(getattr(getattr(agent.env, "config", None), "cwd", "") or os.getcwd()).resolve()),
    }


def save_checkpoint(agent, root: Path, boundary: str) -> Path:
    state = {
        "version": 1,
        "boundary": boundary,
        "identity": identity(agent),
        "messages": agent.messages,
        "extra_template_vars": agent.extra_template_vars,
        "cost": agent.cost,
        "n_calls": agent.n_calls,
        "n_consecutive_format_errors": agent.n_consecutive_format_errors,
        "elapsed_seconds": max(0, time.time() - agent._start_time),
    }
    payload = _encoded(state)
    envelope = _encoded({"sha256": hashlib.sha256(payload).hexdigest(), "state": state})
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{time.time_ns()}-{uuid4().hex}.json"
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=root)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(envelope)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def load_checkpoint(agent, path: Path):
    envelope = json.loads(Path(path).read_bytes())
    state = envelope["state"]
    if hashlib.sha256(_encoded(state)).hexdigest() != envelope["sha256"]:
        raise ValueError("Checkpoint integrity check failed")
    if state.get("version") != 1 or state.get("boundary") not in ("initial", "step"):
        raise ValueError("Checkpoint is not a resumable boundary")
    if state.get("identity") != identity(agent):
        raise ValueError("Checkpoint agent, model, environment or working directory does not match")
    if not isinstance(state.get("messages"), list) or not state["messages"]:
        raise ValueError("Invalid checkpoint messages")
    agent.messages = state["messages"]
    agent.extra_template_vars = state["extra_template_vars"]
    agent.cost = state["cost"]
    agent.n_calls = state["n_calls"]
    agent.n_consecutive_format_errors = state["n_consecutive_format_errors"]
    agent._start_time = time.time() - state["elapsed_seconds"]
