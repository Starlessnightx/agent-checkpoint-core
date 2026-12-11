import json
from collections import defaultdict, deque
from typing import Dict, List
from .schemas import Anchor, Graph, Segment, Step


def _upstream(graph: Graph, starts: List[int], max_hops: int, max_nodes: int):
    incoming = defaultdict(list)
    for edge in graph.edges: incoming[edge.dst].append(edge.src)
    queue = deque((sid, [sid], 0) for sid in starts); found = {}
    while queue and len(found) < max_nodes:
        node, reverse_path, depth = queue.popleft()
        if depth >= max_hops: continue
        for pred in incoming[node]:
            path = [pred] + reverse_path; found.setdefault(pred, path); queue.append((pred, path, depth + 1))
    return found


def _candidate_map(segments, graph, anchors, max_hops, max_nodes):
    result = {}
    for anchor in anchors:
        if anchor.signal in ("command_error", "missing_artifact"):
            paths = {anchor.anchor_step_id: [anchor.anchor_step_id]}
        else:
            paths = _upstream(graph, sorted(set([anchor.anchor_step_id] + anchor.evidence_step_ids)), max_hops, max_nodes)
        for sid in anchor.evidence_step_ids:
            if sid <= anchor.anchor_step_id: paths.setdefault(sid, [] if sid != anchor.anchor_step_id else [sid])
        seg = next((s for s in segments if s.start_step <= anchor.anchor_step_id <= s.end_step), None)
        if seg and len(paths) < 3 and anchor.signal not in ("command_error", "missing_artifact"):
            for sid in range(max(seg.start_step, anchor.anchor_step_id - 4), anchor.anchor_step_id): paths.setdefault(sid, [])
        result[anchor.anchor_id] = paths
    return result


def _fallback_reason(anchor, source, path, graph, recovered):
    if source == anchor.anchor_step_id:
        if anchor.signal == "questionable_assumption":
            return "Step {} directly introduces the questionable decision: {}".format(source, anchor.evidence_text)
        if anchor.signal in ("command_error", "missing_artifact"):
            suffix = "; later successful recovery evidence lowers its priority" if source in recovered else ""
            return "Step {} is where the error is first observed and occurs within the Step: {}{}".format(source, anchor.evidence_text, suffix)
        return "Step {} is the anomaly evidence location itself. This confirms where the issue appears, not an earlier causal source: {}".format(source, anchor.evidence_text)
    if path:
        edge_map = {(e.src, e.dst): e for e in graph.edges}
        descriptions = []
        for left, right in zip(path, path[1:]):
            edge = edge_map.get((left, right))
            if edge: descriptions.append("{}→{} {} ({})".format(left, right, edge.kind, edge.evidence))
        chain = "；".join(descriptions) or " → ".join(map(str, path))
        role = "direct supporting evidence" if source in anchor.evidence_step_ids else "upstream graph candidate"
        return "Step {} is {} for Anchor Step {}. Dependency chain: {}. This shows downstream information use, not counterfactual causal proof.".format(source, role, anchor.anchor_step_id, chain)
    if source in anchor.evidence_step_ids:
        return "Step {} is explicit supporting evidence for the Anchor, but no reliable graph edge connects it to Step {}; it remains a same-stage candidate rather than a verified source.".format(source, anchor.anchor_step_id)
    return "Step {} precedes Anchor Step {} in the same stage but lacks a direct dependency path; it is retained only as a fallback candidate.".format(source, anchor.anchor_step_id)


def _fallback(graph, anchors, cmap, top_k):
    recovered = {e.src for e in graph.edges if e.kind == "ERROR_RECOVERY"}; candidates = {}; unresolved = []
    for anchor in anchors:
        paths = cmap.get(anchor.anchor_id, {})
        for source, path in paths.items():
            item = candidates.setdefault(source, {"source_step_id": source, "anchor_step_ids": [], "dependency_paths": [],
                "reason": "", "evidence_step_ids": [],
                "status": "not_llm_verified", "_score": 0})
            item["anchor_step_ids"].append(anchor.anchor_step_id)
            if path and path not in item["dependency_paths"]: item["dependency_paths"].append(path); item["_score"] += 3
            item["evidence_step_ids"] = sorted(set(item["evidence_step_ids"] + [source] + anchor.evidence_step_ids))
            item["_score"] += 2 if anchor.signal not in ("command_error", "missing_artifact") else 1
            if source in anchor.evidence_step_ids and source != anchor.anchor_step_id: item["_score"] += 4
            if source == anchor.anchor_step_id and anchor.signal == "questionable_assumption": item["_score"] += 6
            if source in recovered: item["_score"] -= 3
            specific = _fallback_reason(anchor, source, path, graph, recovered)
            if not item["reason"]: item["reason"] = specific
            elif specific not in item["reason"]: item["reason"] += "；" + specific
        if not paths: unresolved.append(anchor.anchor_id)
    ranked = sorted(candidates.values(), key=lambda x: (-x["_score"], x["source_step_id"]))[:top_k]
    for rank, item in enumerate(ranked, 1):
        item.pop("_score", None); item["rank"] = rank; item["anchor_step_ids"] = sorted(set(item["anchor_step_ids"]))
    return ranked, unresolved


def _llm_diagnose(task, steps, anchors, cmap, llm):
    if llm is None or not llm.enabled or not anchors: return None
    by_id = {s.step_id: s for s in steps}; cases = []
    for anchor in anchors:
        ids = sorted(set(cmap.get(anchor.anchor_id, {})) | set(anchor.evidence_step_ids) | {anchor.anchor_step_id})
        cases.append({"anchor": anchor.to_dict(), "candidates": [{"step_id": sid,
            "summary": by_id[sid].step_summary[:1100], "path": cmap.get(anchor.anchor_id, {}).get(sid, [])}
            for sid in ids if sid in by_id]})
    system = ("You are an execution-trajectory attribution analyzer. Use only the supplied evidence to distinguish source, propagation, anchor, and recovery. "
        "An upstream Step creating a file does not mean it introduced an environment error. Lower the priority of successfully recovered tool errors. "
        "Never output a nonexistent Step or a Step later than its Anchor. Do not propose fixes. Mark cases unresolved when evidence is insufficient. Return JSON only.")
    user = json.dumps({"task": task[:5000], "cases": cases}, ensure_ascii=False) + ('\nReturn {"sources":[{"step_id":21,'
        '"anchor_step_ids":[21],"reason":"evidence-specific reason","evidence_step_ids":[19,20,21],"status":"hypothesis"}],'
        '"unresolved_anchor_ids":[]}。')
    try: return llm.complete_json(system, user)
    except Exception: return None


def diagnose_anchors(task: str, steps: List[Step], segments: List[Segment], graph: Graph, anchors: List[Anchor], llm=None,
                     top_k: int = 5, max_hops: int = 6, max_nodes_per_anchor: int = 12):
    valid = {s.step_id for s in steps}; cmap = _candidate_map(segments, graph, anchors, max_hops, max_nodes_per_anchor)
    fallback, unresolved = _fallback(graph, anchors, cmap, top_k); raw = _llm_diagnose(task, steps, anchors, cmap, llm)
    if raw is None: return {"trajectory_id": "", "task_outcome": "unknown", "suspicious_steps": fallback, "unresolved_anchors": unresolved}
    allowed = defaultdict(set)
    for anchor in anchors: allowed[anchor.anchor_step_id] |= set(cmap.get(anchor.anchor_id, {})) | set(anchor.evidence_step_ids) | {anchor.anchor_step_id}
    results = []
    for item in raw.get("sources", []):
        try:
            sid = int(item.get("step_id")); anchor_ids = sorted(set(int(x) for x in item.get("anchor_step_ids", []))); evidence = sorted(set(int(x) for x in item.get("evidence_step_ids", [])))
        except (TypeError, ValueError): continue
        if sid not in valid or not anchor_ids or not evidence or not set(evidence) <= valid: continue
        if any(sid not in allowed[a] or sid > a for a in anchor_ids): continue
        reason = str(item.get("reason", "")).strip()
        if not reason: continue
        paths = []
        for anchor in anchors:
            if anchor.anchor_step_id in anchor_ids:
                path = cmap.get(anchor.anchor_id, {}).get(sid, [])
                if path and path not in paths: paths.append(path)
        results.append({"source_step_id": sid, "anchor_step_ids": anchor_ids, "dependency_paths": paths,
                        "reason": reason, "evidence_step_ids": evidence, "status": "hypothesis"})
    dedup = {}
    for item in results:
        sid = item["source_step_id"]
        if sid not in dedup: dedup[sid] = item
        else:
            dedup[sid]["anchor_step_ids"] = sorted(set(dedup[sid]["anchor_step_ids"] + item["anchor_step_ids"])); dedup[sid]["evidence_step_ids"] = sorted(set(dedup[sid]["evidence_step_ids"] + item["evidence_step_ids"]))
    ranked = list(dedup.values())[:top_k]
    for rank, item in enumerate(ranked, 1): item["rank"] = rank
    if not ranked and anchors: ranked = fallback
    unresolved_ids = [x for x in raw.get("unresolved_anchor_ids", []) if any(a.anchor_id == x for a in anchors)]
    return {"trajectory_id": "", "task_outcome": "unknown", "suspicious_steps": ranked, "unresolved_anchors": unresolved_ids}
