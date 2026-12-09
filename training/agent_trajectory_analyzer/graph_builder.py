import os
import re
from collections import defaultdict
from typing import Dict, List, Tuple

from .schemas import Edge, Graph, Step

STOPWORDS = {"about", "after", "before", "candidate", "clear", "could", "effect", "from", "have", "into", "output", "result", "step", "that", "their", "these", "this", "using", "with"}


def _norm(path: str) -> str:
    return os.path.normpath(path).replace("\\", "/")


def _targeted_recovery(a: Step, b: Step) -> bool:
    if not a.error_tags:
        return False
    ac = " ".join(x.command for x in a.tool_calls).lower()
    bc = " ".join(x.command for x in b.tool_calls).lower()
    shared = set(a.read_paths + a.exec_paths + a.write_paths) & set(b.read_paths + b.exec_paths + b.write_paths)
    if "missing_module" in a.error_tags and ("pythonpath" in bc or shared):
        return True
    if "missing_file" in a.error_tags and shared:
        return True
    if "missing_command" in a.error_tags:
        first = ac.split()[0] if ac.split() else ""
        return bool(first and first in bc and ac != bc)
    return False


def _decision_feedback(prior: Step, current: Step):
    """Return evidence when a decision explicitly follows comparative output.

    This stays adjacent and requires both a comparison cue and shared meaningful
    vocabulary, avoiding a generic edge for every Observation followed by text.
    """
    output = "\n".join(o.summary for o in prior.observations)
    decision = current.assistant_text + "\n" + "\n".join(c.command for c in current.tool_calls)
    if not output.strip() or not decision.strip(): return ""
    if not re.search(r"\b(?:diff(?:erence)?|versus|\bvs\b|compare|comparison|correlation|error|mae|bic|score)\b", output, re.I): return ""
    if not re.search(r"\b(?:use|choose|select|adopt|replace|blend|weight|modify|switch)\w*\b", decision, re.I): return ""
    words = lambda text: {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{4,}", text) if w.lower() not in STOPWORDS}
    shared = sorted(words(output) & words(decision))
    if not shared: return ""
    return "decision follows comparative output; shared terms: {}".format(", ".join(shared[:6]))


def build_dependency_graph(steps: List[Step], max_error_window: int = 3) -> Graph:
    last_writer: Dict[str, int] = {}
    raw: List[Edge] = []
    for step in steps:
        for path in step.read_paths + step.exec_paths:
            p = _norm(path)
            if p in last_writer and last_writer[p] < step.step_id:
                raw.append(Edge(last_writer[p], step.step_id, "FILE_USE", "read/execute {}".format(path), "command_parse"))
        for path in step.write_paths:
            p = _norm(path)
            if p in last_writer and last_writer[p] < step.step_id:
                raw.append(Edge(last_writer[p], step.step_id, "FILE_MODIFY", "modify {}".format(path), "command_parse"))
            last_writer[p] = step.step_id
        for prior in steps[max(0, step.step_id - max_error_window - 1):step.step_id - 1]:
            if _targeted_recovery(prior, step):
                raw.append(Edge(prior.step_id, step.step_id, "ERROR_RECOVERY", "targeted retry after {}".format(",".join(prior.error_tags)), "heuristic"))
        if step.step_id > 1:
            prior = steps[step.step_id - 2]
            evidence = _decision_feedback(prior, step)
            if evidence:
                raw.append(Edge(prior.step_id, step.step_id, "OUTPUT_USE", evidence, "heuristic"))
        command = "\n".join(call.command for call in step.tool_calls)
        # Explicit reuse of a path or long identifier printed by a prior Step.
        # This is intentionally lexical and bounded; it does not infer that all
        # visible observations influenced a decision.
        for prior in steps[max(0, step.step_id - 31):step.step_id - 1]:
            output = "\n".join(o.summary for o in prior.observations)
            tokens = set(re.findall(r"(?:/[A-Za-z0-9_.\-/]+|(?:\d+\.){5,}\d+)", output))
            tokens = {token for token in tokens if token[0].isdigit() or (token.count("/") >= 2 and "." in token.rsplit("/", 1)[-1])}
            reused = [token for token in tokens if token in command]
            if reused:
                raw.append(Edge(prior.step_id, step.step_id, "OUTPUT_USE", "explicitly reused {}".format(reused[0][:160]), "heuristic"))
    grouped: Dict[Tuple[int, int, str], List[Edge]] = defaultdict(list)
    for edge in raw:
        if edge.src < edge.dst:
            grouped[(edge.src, edge.dst, edge.kind)].append(edge)
    edges = []
    for key, values in sorted(grouped.items()):
        evidence = "; ".join(dict.fromkeys(v.evidence for v in values))
        edges.append(Edge(key[0], key[1], key[2], evidence, values[0].provenance))
    return Graph([{"id": s.step_id} for s in steps], edges)

