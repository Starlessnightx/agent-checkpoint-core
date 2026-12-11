import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from agent_trajectory_analyzer.cli import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.home() / "agent_checkpoint")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--instance", default="")
    parser.add_argument("--max-llm-calls", type=int, default=6)
    args = parser.parse_args()
    missing = [name for name in ("BINGXING_URL", "BINGXING_TOKEN", "BINGXING_MODEL") if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")
    os.environ["ANTHROPIC_BASE_URL"] = os.environ["BINGXING_URL"]
    os.environ["ANTHROPIC_AUTH_TOKEN"] = os.environ["BINGXING_TOKEN"]
    os.environ["ANTHROPIC_MODEL"] = os.environ["BINGXING_MODEL"]

    results = []
    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    if args.instance:
        rows = [row for row in rows if row["instance_id"] == args.instance]
    for row in rows:
        instance_id = row["instance_id"]
        trajectory = args.root / "tasks" / instance_id / "baseline" / "trajectory.json"
        if not trajectory.is_file():
            results.append({"instance_id": instance_id, "status": "missing_trajectory"})
            continue
        output = args.root / "tasks" / instance_id / "analysis" / "baseline"
        try:
            run(SimpleNamespace(input=str(trajectory), output_dir=str(output), env_file="", top_k=5,
                                max_llm_calls=args.max_llm_calls, llm_timeout=180))
            report = json.loads((output / "analysis_report.json").read_text())
            results.append({"instance_id": instance_id, "status": "analyzed",
                            "suspicious_steps": len(report.get("suspicious_steps", [])),
                            "analysis": str(output)})
        except Exception as exc:
            results.append({"instance_id": instance_id, "status": type(exc).__name__, "error": str(exc)})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    target = args.root / "analysis-summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(target)


if __name__ == "__main__":
    main()
