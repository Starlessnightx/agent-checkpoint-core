"""Map ranked stage-screen diagnoses to saved execution boundaries."""

from pathlib import Path
from zipfile import ZipFile

from minisweagent.evolver.analysis import read


FILES = {
    "steps.json", "segments.json", "graph.json", "anchors.json", "analysis_report.json",
    "parse_warnings.json", "usage.json", "task.txt",
}


def import_archive(archive: Path, output: Path) -> None:
    with ZipFile(archive) as zipped:
        members = {}
        for item in zipped.infolist():
            path = Path(item.filename)
            if path.name not in FILES or "__MACOSX" in path.parts or item.is_dir():
                continue
            if path.name in members or item.file_size > 64 * 1024**2:
                raise ValueError("Duplicate or oversized stage-screen file")
            members[path.name] = item
        if members.keys() != FILES:
            raise ValueError("Incomplete stage-screen archive")
        data = {name: zipped.read(item) for name, item in members.items()}
    output.mkdir(parents=True, exist_ok=False)
    for name, payload in data.items():
        (output / name).write_bytes(payload)


def evidence_context(analysis: Path, steps: list[dict]) -> tuple[dict, dict]:
    ids = {step["step_id"] for step in steps}
    segments = {}
    for segment in read(analysis / "segments.json"):
        start, end = segment["start_step"], segment["end_step"]
        covered = set(range(start, end + 1)) if start in ids and end in ids else set()
        if not covered or covered - ids or covered.intersection(segments):
            raise ValueError("Stage-screen segments contain invalid or overlapping steps")
        segments.update(dict.fromkeys(covered, segment))
    if segments.keys() != ids:
        raise ValueError("Stage-screen segments must cover the trajectory")
    edges = {}
    for edge in read(analysis / "graph.json")["edges"]:
        key = (edge["src"], edge["dst"])
        if set(key) - ids or key[0] >= key[1] or not edge.get("evidence"):
            raise ValueError("Invalid stage-screen dependency edge")
        edges.setdefault(key, []).append(edge)
    return segments, edges


def select(steps: list[dict], report: dict, checkpoints: list[dict], *, segments: dict | None = None,
           edges: dict | None = None, anchors: list[dict] | None = None) -> list[dict]:
    by_step = {step["step_id"]: step for step in steps}
    ready = [node for node in checkpoints if node["can_continue_recorded_dependencies"]]
    selected = []
    for source in sorted(report["suspicious_steps"], key=lambda item: (item["rank"], item["source_step_id"])):
        sid = source["source_step_id"]
        step = by_step.get(sid)
        if step is None:
            raise ValueError("Report contains an unknown source step")
        paths = []
        for path in source.get("dependency_paths", []):
            if not path or path[0] != sid or any(i not in by_step for i in path) or any(a >= b for a, b in zip(path, path[1:])):
                raise ValueError("Invalid stage-screen dependency path")
            links = [(edges or {}).get(pair, []) for pair in zip(path, path[1:])]
            paths.append({"steps": path, "graph_supported": bool(links) and all(links),
                          "edges": [edge for group in links for edge in group]})
        eligible = [node for node in ready if node["model_call_count"] < step["model_call"]]
        if not eligible:
            continue
        node = max(eligible, key=lambda item: (item["model_call_count"], item["audit_cursor"]))
        selected.append(dict(checkpoint_id=node["id"], source_step_id=sid, source_model_call=step["model_call"],
                             model_call=node["model_call_count"], evidence_step_ids=source["evidence_step_ids"],
                             rank=source["rank"], diagnosis_status=source.get("status"), reason=source.get("reason"),
                             dependency_paths=paths, stage=(segments or {}).get(sid),
                             anchors=[a for a in anchors or [] if a["anchor_step_id"] in source.get("anchor_step_ids", [])]))
    return selected
