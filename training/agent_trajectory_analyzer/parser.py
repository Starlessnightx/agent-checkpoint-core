import os
import re
import shlex
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .adapters.mini_swe_agent import MiniSweAgentAdapter, media_content, text_content
from .schemas import Observation, Step, ToolCall

ERROR_PATTERNS = {
    "traceback": r"Traceback \(most recent call last\)",
    "missing_module": r"ModuleNotFoundError|No module named",
    "missing_file": r"FileNotFoundError|No such file",
    "permission_denied": r"Permission denied",
    "missing_command": r"command not found|not recognized as an internal or external command",
    "assertion_error": r"AssertionError",
}
PATH_TOKEN = r"(?:[A-Za-z]:[\\/][^\s'\";|&<>]+|/[^\s'\";|&<>]+|\.?\.?/[\w.\-/]+|[\w.-]+\.(?:py|sh|json|pkl|sdf|mol2|txt|log|csv|yaml|yml))"


def _tool_calls(message: Dict[str, Any]) -> List[ToolCall]:
    result = []
    for order, call in enumerate(message.get("tool_calls") or []):
        fn = call.get("function") or {}
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                import json
                args = json.loads(args)
            except Exception:
                args = {"command": args}
        command = args.get("command") or args.get("cmd") or args.get("input") or ""
        result.append(ToolCall(str(call.get("id") or call.get("tool_call_id") or ""), str(fn.get("name") or call.get("name") or "unknown"), str(command), order))
    return result


def _returncode(message: Dict[str, Any], text: str, warnings: List[Dict[str, Any]], index: int) -> Optional[int]:
    extra = message.get("extra") or {}
    structured = extra.get("returncode")
    tagged = re.search(r"<returncode>\s*(-?\d+)\s*</returncode>", text, re.I)
    tagged_value = int(tagged.group(1)) if tagged else None
    if structured is not None:
        try:
            structured = int(structured)
        except (TypeError, ValueError):
            structured = None
    if structured is not None and tagged_value is not None and structured != tagged_value:
        warnings.append({"message_index": index, "warning": "returncode_mismatch", "structured": structured, "tagged": tagged_value})
    return structured if structured is not None else tagged_value


def summarize_observation(text: str, limit: int = 1800) -> str:
    if len(text) <= limit:
        return text
    lines = text.splitlines()
    error_lines = [x for x in lines if any(re.search(p, x, re.I) for p in ERROR_PATTERNS.values())]
    summary = "\n".join(lines[:8] + (["... <truncated> ..."] if len(lines) > 16 else []) + lines[-8:] + error_lines[:8])
    return summary[:limit]


def _clean_path(path: str) -> str:
    return path.strip("'\"()[],").replace("\\", "/")


def extract_access(command: str) -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    reads: Set[str] = set()
    writes: Set[str] = set()
    execs: Set[str] = set()
    unknown: Set[str] = set()
    # Shell redirections and common file operations.
    for match in re.finditer(r"(?:^|[;&|]\s*|\s)(?:cat\s+)?(?:>|>>)\s*(" + PATH_TOKEN + r")", command):
        writes.add(_clean_path(match.group(1)))
    for match in re.finditer(r"\b(?:tee)(?:\s+-\w+)*\s+(" + PATH_TOKEN + r")", command):
        writes.add(_clean_path(match.group(1)))
    for match in re.finditer(r"\b(?:touch|rm)(?:\s+-\w+)*\s+([^\n;&|]+)", command):
        for path in re.findall(PATH_TOKEN, match.group(1)):
            writes.add(_clean_path(path))
    for match in re.finditer(r"\b(?:sed)\s+-i(?:\S*)?(?:\s+[^\s]+)+\s+(" + PATH_TOKEN + r")", command):
        writes.add(_clean_path(match.group(1)))
    for match in re.finditer(r"\b(?:cp|mv)(?:\s+-\w+)*\s+(" + PATH_TOKEN + r")\s+(" + PATH_TOKEN + r")", command):
        reads.add(_clean_path(match.group(1))); writes.add(_clean_path(match.group(2)))
    for match in re.finditer(r"\b(?:cat|head|tail|less|source|\.)(?:\s+-\w+)*\s+(" + PATH_TOKEN + r")", command):
        reads.add(_clean_path(match.group(1)))
    for match in re.finditer(r"\b(?:python\d*|bash|sh)\s+(?!-)(" + PATH_TOKEN + r")", command):
        p = _clean_path(match.group(1)); execs.add(p); reads.add(p)
    for match in re.finditer(r"\bopen\(\s*['\"]([^'\"]+)['\"]\s*(?:,\s*['\"]([^'\"]+)['\"])?", command):
        p, mode = _clean_path(match.group(1)), (match.group(2) or "r")
        (writes if any(x in mode for x in "wax+") else reads).add(p)
    # Resolve simple Python imports only when an explicit literal PYTHONPATH makes
    # the module location statically visible.
    pythonpath = re.search(r"\bPYTHONPATH=([^\s;&|]+)", command)
    if pythonpath:
        root = _clean_path(pythonpath.group(1).split(os.pathsep)[0])
        for match in re.finditer(r"(?m)^\s*(?:from\s+([A-Za-z_]\w*)\s+import|import\s+([A-Za-z_]\w*))", command):
            module = match.group(1) or match.group(2)
            reads.add(root.rstrip("/") + "/" + module + ".py")
    for match in re.finditer(PATH_TOKEN, command):
        p = _clean_path(match.group(0))
        if p not in reads and p not in writes and p not in execs:
            unknown.add(p)
    return reads, writes, execs, unknown


def parse_trajectory(raw: Dict[str, Any], warnings: Optional[List[Dict[str, Any]]] = None) -> List[Step]:
    warnings = warnings if warnings is not None else []
    messages = MiniSweAgentAdapter(raw).messages()
    tool_results: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for index, message in enumerate(messages):
        if message.get("role") == "tool":
            tool_results.setdefault(str(message.get("tool_call_id") or ""), []).append((index, message))
    steps: List[Step] = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        calls = _tool_calls(message)
        if not calls:
            continue
        observations: List[Observation] = []
        reads: Set[str] = set(); writes: Set[str] = set(); execs: Set[str] = set(); unknown: Set[str] = set()
        tags: Set[str] = set()
        for call in calls:
            r, w, e, u = extract_access(call.command)
            reads |= r; writes |= w; execs |= e; unknown |= u
            matches = tool_results.get(call.call_id, [])
            if not matches:
                warnings.append({"message_index": index, "call_id": call.call_id, "warning": "missing_tool_result"})
            for result_index, result in matches:
                text = text_content(result.get("content"))
                extra = result.get("extra") or {}
                raw_output = extra.get("raw_output")
                if raw_output and len(str(raw_output)) > len(text):
                    text = str(raw_output)
                rc = _returncode(result, text, warnings, result_index)
                if rc not in (None, 0): tags.add("nonzero_returncode")
                for tag, pattern in ERROR_PATTERNS.items():
                    if re.search(pattern, text, re.I): tags.add(tag)
                media = media_content(result.get("content"))
                observations.append(Observation(call.call_id, rc, text, summarize_observation(text), result_index, len(text), media))
        if len(re.findall(r"(?:&&|;|\|\|)", "\n".join(c.command for c in calls))) and "nonzero_returncode" in tags:
            tags.add("partial_failure_possible")
        sid = len(steps) + 1
        rc_text = ",".join("?" if o.returncode is None else str(o.returncode) for o in observations) or "missing"
        tools = ", ".join((c.command.strip().splitlines() or [c.tool])[0][:100] for c in calls)
        assistant = re.sub(r"\s+", " ", text_content(message.get("content"))).strip()[:280]
        media_count = sum(len(o.media) for o in observations)
        salient = []
        for observation in observations:
            lines = [x.strip() for x in observation.summary.splitlines() if x.strip() and not x.startswith("<")]
            salient.extend(lines[:2])
        summary = "Step {}: {}; returncode={}; decision={}; result={}; media={}".format(
            sid, tools, rc_text, assistant or "(none)", " | ".join(salient)[:420] or "(no text)", media_count)
        steps.append(Step(sid, index, text_content(message.get("content")), calls, observations,
                          sorted(reads), sorted(writes), sorted(execs), sorted(unknown), sorted(tags), summary,
                          message.get("timestamp")))
    return steps

