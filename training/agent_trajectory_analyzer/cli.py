import argparse
import json
import os
import time
from pathlib import Path

from .adapters.mini_swe_agent import MiniSweAgentAdapter
from .config import DEFAULTS, config_hash
from .diagnose import diagnose_anchors
from .graph_builder import build_dependency_graph
from .llm_client import LLMClient
from .parser import parse_trajectory
from .screen import screen_trajectory
from .segmentation import segment_steps


def load_env(path: str) -> None:
    if not path:
        return
    with open(path, encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def dump(path: Path, value) -> None:
    if isinstance(value, list):
        value = [x.to_dict() if hasattr(x, "to_dict") else x for x in value]
    elif hasattr(value, "to_dict"):
        value = value.to_dict()
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def run(args) -> Path:
    started = time.time()
    load_env(args.env_file)
    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    llm = LLMClient(os.getenv("ANTHROPIC_BASE_URL", ""), os.getenv("ANTHROPIC_AUTH_TOKEN", ""), os.getenv("ANTHROPIC_MODEL", ""), args.max_llm_calls, args.llm_timeout)
    warnings = []
    steps = parse_trajectory(raw, warnings)
    task = MiniSweAgentAdapter(raw).task()
    segments = segment_steps(task, steps, llm, DEFAULTS["segment"]["max_steps_per_segment_fallback"])
    graph = build_dependency_graph(steps, DEFAULTS["graph"]["max_error_window"])
    anchors = screen_trajectory(task, steps, segments, graph, llm, DEFAULTS["screen"]["max_anchors"])
    report = diagnose_anchors(task, steps, segments, graph, anchors, llm, args.top_k)
    report["trajectory_id"] = str((raw.get("info") or {}).get("id") or Path(args.input).stem)
    report["usage"] = llm.usage
    metadata = {"config_hash": config_hash(DEFAULTS), "prompt_version": "v1", "model_id": llm.model or None, "runtime_seconds": round(time.time() - started, 3)}
    dump(out / "steps.json", steps); dump(out / "segments.json", segments); dump(out / "graph.json", graph)
    dump(out / "anchors.json", anchors); dump(out / "analysis_report.json", report); dump(out / "usage.json", {**llm.usage, **metadata})
    dump(out / "parse_warnings.json", warnings)
    (out / "task.txt").write_text(task, encoding="utf-8")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze an agent execution trajectory")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env-file", default="")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-llm-calls", type=int, default=6)
    parser.add_argument("--llm-timeout", type=int, default=120)
    args = parser.parse_args(argv)
    result = run(args)
    print(str(result.resolve()))


if __name__ == "__main__":
    main()

