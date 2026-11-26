"""Identify the last recoverable state before the error-only patch can take effect."""
import json
from pathlib import Path

from forkevo_real_analysis import outcome
from forkevo_real_baselines import OUT
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import atomic_json

TASKS = ("mendota-ice-phenology", "symbolic-regression")


def source(repo, evaluation):
    folder = Path(evaluation["output"]) / "agent"
    meta = json.loads((folder / "checkpoint-result.json").read_text())
    run = repo.get_run(meta["run_id"])
    trajectory = json.loads(Path(meta["trajectory"]).read_text())["messages"]
    trigger = next((i for i, m in enumerate(trajectory)
                    if m["role"] == "tool" and
                    (m.get("extra", {}).get("returncode") not in (None, 0)
                     or m.get("extra", {}).get("exception_info"))), None)
    checkpoint = None
    if trigger is not None:
        checkpoint = next((n["id"] for n in repo.ancestors(meta["checkpoint_id"], 10000)
                           if n["resume_phase"] == "next_query" and n["audit_cursor"] <= trigger), None)
    return dict(run_id=run["id"], first_trigger_message=trigger, checkpoint=checkpoint,
                status=("triggered" if checkpoint else "missing_checkpoint" if trigger is not None
                        else "not_triggered"), original=outcome(evaluation))


def main():
    repo = Repository(OUT/"store")
    rows = {}
    for task in TASKS:
        path = OUT/"baseline"/task/"checkpoint-evaluation.json"
        rows[task] = source(repo, json.loads(path.read_text()))
    atomic_json(OUT/"reward-accuracy-preflight.json", rows)
    for name, row in rows.items():
        print(name, row["status"], row["first_trigger_message"], row["checkpoint"])


if __name__ == "__main__":
    main()
