#!/usr/bin/env python3
"""Tiny ReAct loop: one think+action pair is exactly one checkpointed step."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import urllib.request


SYSTEM = """You are a minimal coding agent in /app. Return only JSON:
{"thought":"...","action":{"tool":"cmd|read_file|write_file|list_files|finish",...}}
cmd needs command; read_file needs path; write_file needs path and content; list_files has optional path.
Use one action per turn. Never put secrets in thought/action. Finish when the task is complete."""


def complete_openai(messages):
    url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    body = json.dumps({"model": os.environ["AGENT_MODEL"], "messages": messages,
                       "temperature": 0, "response_format": {"type": "json_object"}}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json",
                                 "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(json.load(r)["choices"][0]["message"]["content"])


def complete_anthropic(messages):
    base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    url = base + ("/messages" if base.endswith("/v1") else "/v1/messages")
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    chat = [m for m in messages if m["role"] != "system"]
    headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["ANTHROPIC_AUTH_TOKEN"]
    else:
        headers["x-api-key"] = os.environ["ANTHROPIC_API_KEY"]
    last_text = ""
    for attempt in range(3):
        body = json.dumps({"model": os.environ["ANTHROPIC_MODEL"], "system": system,
                           "messages": chat, "max_tokens": 4096, "temperature": 0}).encode()
        req = urllib.request.Request(url, data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=180) as r:
            response = json.load(r)
        # Compatible gateways sometimes use a non-standard content type while
        # retaining the Anthropic text field.
        text = "".join(x.get("text", "") for x in response.get("content", []))
        last_text = text
        if text.strip().startswith("```"):
            text = text.strip().split("\n", 1)[1].rsplit("```", 1)[0]
        start = text.find("{")
        if start >= 0:
            try:
                value, _ = json.JSONDecoder().raw_decode(text[start:])
                if isinstance(value, dict) and "thought" in value and "action" in value:
                    return value
            except json.JSONDecodeError:
                pass
        chat.extend([
            {"role": "assistant", "content": last_text or "(empty response)"},
            {"role": "user", "content":
             "Invalid format. Re-send the same decision as exactly one JSON object with keys "
             "thought and action. Do not include markdown, analysis, or text outside JSON."},
        ])
    raise ValueError("model failed to return action JSON after 3 attempts: " + repr(last_text[:500]))


def complete(messages):
    if os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY"):
        return complete_anthropic(messages)
    return complete_openai(messages)


def shell_quote(s):
    return "'" + s.replace("'", "'\\''") + "'"


def action_command(action):
    tool = action["tool"]
    if tool == "cmd": return action["command"]
    if tool == "read_file": return "sed -n '1,240p' -- " + shell_quote(action["path"])
    if tool == "list_files": return "find -- " + shell_quote(action.get("path", ".")) + " -maxdepth 2 -type f | head -200"
    if tool == "write_file":
        content = action["content"]
        return "python3 -c " + shell_quote("from pathlib import Path; Path(" + repr(action["path"]) + ").write_text(" + repr(content) + ")")
    if tool == "finish": return None
    raise ValueError(f"unsupported tool: {tool}")


def checkpoint_history(task, manager, max_records=12, max_observation=4000):
    """Rehydrate model context from the trajectory stored in the image."""
    status = subprocess.run([manager, "status", "--task", task], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if status.returncode:
        raise RuntimeError(status.stderr)
    meta = json.loads(status.stdout)
    proc = subprocess.run(["docker", "exec", meta["container"], "sh", "-lc",
                           "cat /opt/checkpoint-agent/state/trajectory.jsonl 2>/dev/null || true"],
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    records = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    records = [r for r in records if r.get("action", {}).get("tool") != "init"][-max_records:]
    messages = []
    for record in records:
        decision = {"thought": record.get("thought", ""), "action": record.get("action", {})}
        messages.extend([
            {"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)},
            {"role": "user", "content": "Observation:\n" + record.get("observation", "")[-max_observation:]},
        ])
    return messages


def main():
    p = argparse.ArgumentParser(); p.add_argument("--task", required=True)
    goals = p.add_mutually_exclusive_group(required=True)
    goals.add_argument("--goal"); goals.add_argument("--goal-file")
    p.add_argument("--max-steps", type=int, default=20); p.add_argument("--manager", default="./checkpoint_agent.py")
    a = p.parse_args()
    lock_path = os.path.expanduser(f"~/.agent-checkpoint/tasks/{a.task}/run.lock")
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    run_lock = open(lock_path, "w")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another agent is already running task {a.task}")
    goal = open(a.goal_file).read() if a.goal_file else a.goal
    history = checkpoint_history(a.task, a.manager)
    messages = [{"role": "system", "content": SYSTEM}]
    if history:
        messages.append({"role": "user", "content":
                         "The following messages are the execution history restored from this checkpoint."})
        messages.extend(history)
    messages.append({"role": "user", "content": "Continue from the restored checkpoint. New goal:\n" + goal})
    for _ in range(a.max_steps):
        decision = complete(messages); thought = decision["thought"]; action = decision["action"]
        command = action_command(action)
        if command is None:
            print(thought); return
        proc = subprocess.run([a.manager, "exec", "--task", a.task, "--thought", thought,
                               "--command", command], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        observation = proc.stderr[-20000:]
        messages += [{"role": "assistant", "content": json.dumps(decision)},
                     {"role": "user", "content": "Observation:\n" + observation}]
        if proc.returncode: raise SystemExit(proc.stderr)
    raise SystemExit("max steps reached")


if __name__ == "__main__": main()
