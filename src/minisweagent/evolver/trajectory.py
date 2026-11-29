"""Evidence extracted from mini-SWE-agent trajectories."""

import json
import re
from collections import defaultdict, deque


def content(value: object) -> str:
    if isinstance(value, list):
        return "\n".join(x.get("text", "") for x in value if isinstance(x, dict))
    return value if isinstance(value, str) else ""


PATH = r"(?:/|\./|\.\./)[\w./-]+"


def parse(raw: dict) -> tuple[list[dict], list[dict]]:
    steps, warnings = [], []
    calls = {}
    pending = defaultdict(list)
    model_call = 0
    text_pending = deque()
    for index, message in enumerate(raw["messages"]):
        role = message["role"]
        if role == "tool":
            pending[message.get("tool_call_id")].append((index, message))
        if role != "assistant":
            if role == "user" and text_pending and "returncode" in (message.get("extra") or {}):
                pending[text_pending.popleft()].append((index, message))
            continue
        text_pending.clear()
        model_call += 1
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            actions = (message.get("extra") or {}).get("actions", [])
            tool_calls = [
                dict(id=f"text:{model_call}:{order}", function=dict(name="bash", arguments=action))
                for order, action in enumerate(actions)
            ]
            text_pending.extend(call["id"] for call in tool_calls)
        if not tool_calls:
            continue
        step = dict(step_id=len(steps) + 1, message_index=index, model_call=model_call,
                    assistant_text=content(message.get("content")), tool_calls=[], observations=[],
                    read_paths=[], write_paths=[], exec_paths=[], unknown_access=[], error_tags=[],
                    timestamp=message.get("timestamp", (message.get("extra") or {}).get("timestamp")))
        steps.append(step)
        for order, call in enumerate(tool_calls):
            func = call.get("function", {})
            args = func.get("arguments", {})
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                args = {}
                warnings.append(dict(message_index=index, call_id=call.get("id"), warning="invalid_arguments"))
            command = args.get("command", "") if isinstance(args, dict) else ""
            command = command if isinstance(command, str) else ""
            call_id = call.get("id")
            step["tool_calls"].append(dict(call_id=call_id, tool=func.get("name"), command=command, order=order))
            if not call_id or call_id in calls:
                warnings.append(dict(message_index=index, call_id=call_id, warning="missing_or_duplicate_call_id"))
            else:
                calls[call_id] = step
            for key, pattern in {
                "write_paths": rf"(?:>>?\s*|\btee\s+)['\"]?({PATH})",
                "exec_paths": rf"(?:^|[;&|\n])\s*(?:python[\d.]*|bash|Rscript|sh)\s+['\"]?({PATH})",
                "read_paths": rf"(?:^|[;&|\n])\s*(?:cat|head|tail|grep|rg|wc)\s+[^\n;&|<>]*",
            }.items():
                values = re.findall(pattern, command)
                if key == "read_paths":
                    values = [p for line in values for p in re.findall(PATH, line)]
                step[key] = sorted(set(step[key]) | set(values))
            step["unknown_access"] = sorted(
                (set(step["unknown_access"]) | set(re.findall(PATH, command)))
                - set(step["write_paths"] + step["exec_paths"] + step["read_paths"])
            )
        step["step_summary"] = f"Step {step['step_id']}: " + " | ".join(c["command"][:180] for c in step["tool_calls"])
    for call_id, outputs in pending.items():
        step = calls.get(call_id)
        for index, message in outputs:
            if step is None or len(outputs) > 1:
                warnings.append(dict(message_index=index, call_id=call_id,
                                     warning="unmatched_observation" if step is None else "multiple_observations"))
            if step is None:
                continue
            raw_text = content(message.get("content"))
            tag = re.search(r"<returncode>\s*(-?\d+)\s*</returncode>", raw_text)
            code = message.get("returncode", (message.get("extra") or {}).get("returncode"))
            if type(code) is not int:
                code = int(tag.group(1)) if tag else None
            if code is None:
                warnings.append(dict(message_index=index, call_id=call_id, warning="unknown_returncode"))
            step["observations"].append(dict(call_id=call_id, returncode=code, text=raw_text,
                                            summary=raw_text[:1800], message_index=index, raw_length=len(raw_text),
                                            raw_output=(message.get("extra") or {}).get("raw_output"),
                                            agent_visible_output=raw_text,
                                            timeout_recovery=(message.get("extra") or {}).get("timeout_recovery"),
                                            media=[item for item in message["content"]
                                                   if isinstance(item, dict) and item.get("type") not in (None, "text")]
                                            if isinstance(message.get("content"), list) else []))
            if code not in (None, 0) or "Traceback (most recent call last):" in raw_text:
                step["error_tags"].append("command_error")
            if re.search(r"No such file or directory|FileNotFoundError:", raw_text):
                step["error_tags"].append("missing_artifact")
    for call_id in calls.keys() - pending.keys():
        warnings.append(dict(message_index=calls[call_id]["message_index"], call_id=call_id, warning="missing_observation"))
    return steps, sorted(warnings, key=lambda w: (w["message_index"], str(w["call_id"]), w["warning"]))


def graph(steps: list[dict]) -> dict:
    writers, errors, edges = {}, {}, []
    for step in steps:
        dst = step["step_id"]
        for kind, paths in (("FILE_USE", step["read_paths"] + step["exec_paths"]), ("FILE_MODIFY", step["write_paths"])):
            for path in sorted(set(paths)):
                if path in writers:
                    edges.append(dict(src=writers[path], dst=dst, kind=kind, evidence=path, provenance="command_parse"))
        writers.update(dict.fromkeys(step["write_paths"], dst))
        for call in step["tool_calls"]:
            command = call["command"]
            src = errors.get(command)
            if command and src is not None and 0 < dst - src <= 3:
                edge = dict(src=src, dst=dst, kind="ERROR_RECOVERY", evidence=command[:180], provenance="exact_command_retry")
                if edge not in edges:
                    edges.append(edge)
            if command and any(obs["call_id"] == call["call_id"] and obs["returncode"] not in (None, 0)
                               for obs in step["observations"]):
                errors[command] = dst
    return dict(nodes=[dict(id=s["step_id"]) for s in steps], edges=edges)


def screen(steps: list[dict], edges: list[dict]) -> list[dict]:
    recovered = {e["src"] for e in edges if e["kind"] == "ERROR_RECOVERY"
                 and any(o["returncode"] == 0 for o in steps[e["dst"] - 1]["observations"])
                 and not steps[e["dst"] - 1]["error_tags"]}
    retries = {e["dst"]: e["src"] for e in edges if e["kind"] == "ERROR_RECOVERY"}
    anchors = []
    for step in steps:
        sid = step["step_id"]
        signals = set(step["error_tags"])
        if sid in retries:
            signals.add("repeated_stall" if "command_error" in signals else "targeted_retry")
        for signal in sorted(signals):
            obs = next((o for o in step["observations"] if o["returncode"] not in (None, 0)), None)
            anchors.append(dict(anchor_id=f"a_{sid}_{signal}", anchor_step_id=sid, signal=signal,
                                evidence_step_ids=sorted({sid, retries.get(sid, sid)}),
                                evidence_text=obs["text"][-750:] if obs else step["step_summary"],
                                origin="rule", status="recovered" if sid in recovered else "unresolved_at_detection",
                                confidence="high" if obs else "medium"))
    return sorted(anchors, key=lambda a: (a["status"] == "recovered", a["signal"] != "repeated_stall",
                                          -a["anchor_step_id"]))[:12]


def diagnose(anchors: list[dict], edges: list[dict], top_k: int) -> tuple[list[dict], list[str]]:
    predecessors = defaultdict(list)
    for edge in edges:
        predecessors[edge["dst"]].append(edge["src"])
    candidates, unresolved = [], []
    for anchor in anchors:
        target = anchor["anchor_step_id"]
        queue, visited = deque([[target]]), {target}
        paths = []
        while queue:
            path = queue.popleft()
            if len(path) > 6 or len(visited) >= 12:
                continue
            for src in sorted(set(predecessors[path[0]]) - visited):
                if len(visited) >= 12:
                    break
                visited.add(src)
                previous = [src, *path]
                paths.append(previous)
                queue.append(previous)
        if not paths:
            unresolved.append(anchor["anchor_id"])
        for path in paths or [[target]]:
            candidates.append(dict(source_step_id=path[0], anchor_step_ids=[target], dependency_paths=[path],
                                   reason=anchor["signal"], evidence_step_ids=sorted(set(path + anchor["evidence_step_ids"])),
                                   status="hypothesis" if len(path) > 1 else "insufficient_evidence"))
    candidates.sort(key=lambda c: c["status"] == "insufficient_evidence")
    unique = {}
    for candidate in candidates:
        record = unique.setdefault(candidate["source_step_id"], candidate)
        if record is not candidate:
            for key in ("anchor_step_ids", "evidence_step_ids"):
                record[key] = sorted(set(record[key] + candidate[key]))
            for path in candidate["dependency_paths"]:
                if path not in record["dependency_paths"]:
                    record["dependency_paths"].append(path)
    return [c | {"rank": i} for i, c in enumerate(list(unique.values())[:top_k], 1)], unresolved


def event_windows(events: list[dict], centers: list[int], radius: int = 1, limit: int = 18) -> list[dict]:
    """Select deterministic neighborhoods around prioritized evidence steps."""
    positions = {event["step"]: index for index, event in enumerate(events)}
    chosen = set()
    for center in centers:
        if center not in positions:
            continue
        index = positions[center]
        for offset in [index, *range(max(0, index - radius), min(len(events), index + radius + 1))]:
            if len(chosen) >= limit:
                break
            chosen.add(offset)
    return [events[index] for index in sorted(chosen)]
