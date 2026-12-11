"""Extract comparable early command sequences and recheck pair accounting."""
import json
from pathlib import Path

from forkevo_open_task import OUT, PATCH, summarize


def commands(state: dict) -> list[str]:
    result = []
    for message in state["messages"]:
        if message["role"] != "assistant":
            continue
        content = message["content"].strip().removeprefix("```json").removesuffix("```").strip()
        try:
            answer = json.loads(content)
        except json.JSONDecodeError:
            continue
        if isinstance(answer, dict) and isinstance(answer.get("command"), str):
            result.append(answer["command"])
    return result


def audit(root: Path = OUT) -> dict:
    rows, early = [], []
    for method, count in (("reference", 24), ("full", 18), ("checkpoint", 18)):
        for index in range(count):
            parent = root / method / str(index)
            row = json.loads((parent / "result.json").read_text())
            assert row["scene"] == (300 if method == "reference" else 600) + index
            for arm, result in row["arms"].items():
                trajectory = json.loads((parent / arm / "trajectory.json").read_text())
                prefix = row["prefixes"]["shared" if method == "checkpoint" else arm]
                n = len(prefix["messages"])
                assert trajectory["messages"][:n] == prefix["messages"]
                assert 0 < result["calls"] == trajectory["calls"] == len(trajectory["events"]) <= 8
                if arm == "H1" and not prefix.get("finished"):
                    assert trajectory["messages"][n]["content"] == PATCH
                else:
                    assert all(m["content"] != PATCH for m in trajectory["messages"])
            assert row["delta"] == row["arms"]["H1"]["reward"] - row["arms"]["H0"]["reward"]
            if method == "full":
                a, b = (commands(row["prefixes"][arm]) for arm in ("H0", "H1"))
                early.append(dict(index=index, scene=row["scene"], H0=a, H1=b, exact_match=a == b))
            rows.append(row)
    report = summarize(rows)
    assert report == json.loads((root / "summary.json").read_text())
    report["early_exact_mismatch"] = sum(not row["exact_match"] for row in early)
    report["early_full_commands"] = early
    return report


if __name__ == "__main__":
    (OUT / "audit.json").write_text(json.dumps(audit(), indent=2))
