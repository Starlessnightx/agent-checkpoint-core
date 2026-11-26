"""Produce the stage-screen interchange files."""

import hashlib
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from minisweagent.evolver.trajectory import content, diagnose, graph, parse, screen


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    Path(temp.name).replace(path)


def read(path: Path):
    return json.loads(path.read_text())


def analyze(trajectory: Path, output: Path, top_k: int = 5) -> dict:
    start = time.monotonic()
    raw = read(trajectory)
    if top_k < 1:
        raise ValueError("top-k must be positive")
    steps, warnings = parse(raw)
    dependency = graph(steps)
    anchors = screen(steps, dependency["edges"])
    candidates, unresolved = diagnose(anchors, dependency["edges"], top_k)
    segments = []
    for offset in range(0, len(steps), 15):
        block = steps[offset:offset + 15]
        first, last = block[0]["step_id"], block[-1]["step_id"]
        segments.append(dict(start_step=first, end_step=last, goal=None, core_decision=None, fallback=True,
                             key_artifacts=sorted({p for s in block for p in s["write_paths"]}),
                             short_summary=f"Tool decisions {first}–{last}", screen_status="rules_only",
                             screen_evidence_step_ids=sorted({i for a in anchors if first <= a["anchor_step_id"] <= last
                                                              for i in a["evidence_step_ids"]})))
    usage = dict(llm_calls=0, input_tokens=0, output_tokens=0, estimated_cost_usd=None, budget_exhausted=False,
                 errors=[], config_hash=hashlib.sha256(f"rules-v1:{top_k}".encode()).hexdigest(),
                 prompt_version=None, model_id=None, runtime_seconds=time.monotonic() - start)
    info = raw.get("info", {})
    reward = info.get("reward")
    outcome = {0: "failed", 1: "passed"}.get(reward, "unknown") if isinstance(reward, (int, float)) else "unknown"
    report = dict(trajectory_id=trajectory.stem, task_outcome=outcome, suspicious_steps=candidates,
                  unresolved_anchors=unresolved, usage=usage, trajectory_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest())
    for name, data in dict(steps=steps, segments=segments, graph=dependency, anchors=anchors,
                           analysis_report=report, usage=usage, parse_warnings=warnings).items():
        save(output / f"{name}.json", data)
    task = next((content(m.get("content")) for m in raw["messages"] if m["role"] == "user"), "")
    (output / "task.txt").write_text(task)
    return report
