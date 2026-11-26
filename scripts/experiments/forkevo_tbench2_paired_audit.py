"""Check shared lineage and actual injection timing before comparing MSE."""
import json
import statistics
from pathlib import Path

from forkevo_tbench2_paired import N, OUT, PATCH, score, summarize
from minisweagent.mini_checkpoint.repository import Repository


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def audit() -> dict:
    rows = load(OUT / "reconciled-pairs.json")
    assert len(rows) == 3*N
    guidance = PATCH.splitlines()[1]
    for row in rows:
        group, i = row["group"], row["index"]
        store = OUT / "stores" / f"{group}-{i}"
        for arm in ("H0", "H1"):
            artifact = row[arm]
            name = Path(artifact["run_output"])
            native = load(name / "agent/checkpoint-result.json")
            evaluation = load(Path(artifact["output"]) / "checkpoint-evaluation.json")
            assert score(evaluation) == {key: value for key, value in artifact.items() if key != "run_output"}
            trajectory = load(Path(native["trajectory"]))
            messages = trajectory["messages"]
            injected = [(j, m) for j, m in enumerate(messages) if guidance in str(m["content"])]
            assert all(m["role"] == "tool" for _, m in injected)
            if injected:
                assert arm == "H1"
                assert all(sum(m["role"] == "assistant" for m in messages[:j]) == 4 for j, _ in injected)
            row[arm]["hint_observations"] = len(injected)
            row[arm]["calls"] = trajectory["info"]["model_stats"]["api_calls"]
            if group == "checkpoint":
                repo = Repository(store)
                run = repo.get_run(native["run_id"])
                source = row["source_checkpoint"]
                assert run["source_checkpoint_id"] == source and run["inherited_calls"] == 3
                state = repo.load_agent(source)
                assert messages[:len(state["messages"])] == state["messages"]
    report = summarize(rows)
    assert report == load(OUT / "reconciled-summary.json")
    for metric, scale in (("official", 1), ("subcases", 63)):
        for group, summary in report[metric]["methods"].items():
            group_rows = [row for row in rows if row["group"] == group]
            control, candidate = ([row[arm][metric] / scale for row in group_rows] for arm in ("H0", "H1"))
            summary["paired_difference_sample_variance"] = statistics.variance(summary["differences"])
            summary["control_candidate_sample_covariance"] = statistics.covariance(control, candidate)
    return dict(results=report, audited_pairs=rows)


if __name__ == "__main__":
    (OUT / "audit.json").write_text(json.dumps(audit(), indent=2) + "\n")
