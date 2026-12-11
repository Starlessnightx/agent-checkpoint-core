"""Summarize complete benchmark traces and separate verifier faults from task scores."""
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "benchmark_runs/forkevo-tbench2"


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def summarize(trial: Path) -> dict:
    evaluation = load(trial / "checkpoint-evaluation.json")
    native = load(trial / "agent/checkpoint-result.json")
    trajectory = trial / "agent/trajectory.json"
    if not trajectory.exists() and native.get("trajectory"):
        trajectory = Path(native["trajectory"])
    if not trajectory.exists():
        trajectory = next((OUT / "stores" / trial.name).glob("runs/*/trajectory.json"), trajectory)
    data = load(trajectory)
    info = data.get("info", {})
    ctrf = load(trial / "verifier/ctrf.json").get("results", {}).get("summary", {})
    verifier_log = trial / "verifier/test-stdout.txt"
    counts = re.findall(r"Summary: (\d+) passed, (\d+) failed out of (\d+) tests",
                        verifier_log.read_text(errors="replace")) if verifier_log.exists() else []
    subcases = dict(zip(("passed", "failed", "total"), map(int, counts[-1]))) if counts else None
    commands = []
    for message in data.get("messages", []):
        for call in message.get("tool_calls") or []:
            arguments = call.get("function", {}).get("arguments", "{}")
            commands.append(json.loads(arguments).get("command", arguments) if isinstance(arguments, str) else arguments)
    return dict(trial=trial.name, status=evaluation.get("status", "pending"),
                reward=(evaluation.get("score", {}).get("rewards") or {}).get("reward"),
                verifier_subcases=subcases,
                verifier_tests=ctrf, verifier_evidence=bool(ctrf.get("tests")),
                exception=evaluation.get("score", {}).get("error_type"), exit_status=info.get("exit_status"),
                calls=info.get("model_stats", {}).get("api_calls"), checkpoint_id=evaluation.get("checkpoint_id"),
                saved_checkpoints=len(list((OUT / "stores" / trial.name).glob("checkpoints/*/manifest.json"))),
                trajectory=str(trajectory) if trajectory.exists() else None, commands=commands)


def main() -> None:
    rows = [summarize(path) for path in sorted((OUT / "trials").iterdir()) if path.is_dir()]
    if len(rows) == 6 and all(row["status"] != "pending" for row in rows):
        (OUT / "audit.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print({key: value for key, value in row.items() if key not in ("commands", "trajectory")})


if __name__ == "__main__":
    main()
