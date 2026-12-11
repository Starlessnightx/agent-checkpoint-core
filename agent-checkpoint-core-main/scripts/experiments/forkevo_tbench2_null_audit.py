"""Verify equal effective settings and recompute the known-zero comparison."""
import json
import statistics
from pathlib import Path

from forkevo_tbench2_null import OUT, depth


def audit(root):
    assert (root/"H0.yaml").read_bytes() == (root/"H1.yaml").read_bytes()
    rows = json.loads((root/"arms.json").read_text())
    assert len(rows) == 12
    task = "schemelike-metacircular-eval" if root == OUT else "constraints-scheduling"
    pilot_store = depth.PILOT/"stores"/f"{task}-0"
    pilot_base = next(pilot_store.glob("bases/*/manifest.json"))
    image = json.loads(pilot_base.read_text())["contract"]["image_id"]
    configs = []
    audits = []
    for row in rows:
        if "official" not in row:
            continue
        assert row["hints"] == 0
        group = "early" if root != OUT and row["group"] == "late" else row["group"]
        trial = root/"trials"/f"{group}-{row['index']}-{row['arm']}-{row['attempt']}"
        request = json.loads((trial/"agent/checkpoint-work/request.json").read_text())
        expected = 6 if root == OUT else 3
        assert request["checkpoint"] == row["source_checkpoint"]
        store = depth.Repository(Path(request["store"]))
        native = json.loads((trial/"agent/checkpoint-result.json").read_text())
        run = store.get_run(native["run_id"])
        assert run["source_checkpoint_id"] == row["source_checkpoint"]
        assert run["inherited_calls"] == (expected if row["source_checkpoint"] else 0)
        state = store.load_agent(row["checkpoint"])
        node = store.get_checkpoint(row["checkpoint"])
        assert node["resume_phase"] == "terminal"
        assert store.base(node["base_id"])["contract"]["image_id"] == image
        configs.append(state["config"])
        audits.append(dict(group="checkpoint" if row["source_checkpoint"] else "full",
                           pair=row["index"], arm=row["arm"], checkpoint_id=row["source_checkpoint"],
                           end=row["checkpoint"], attempt=row["attempt"], calls=state["n_calls"],
                           official=row["official"], subcases=row["subcases"]))
    assert all(c == configs[0] for c in configs)
    if not (root/"summary.json").exists():
        report = json.loads((root/"completion-audit.json").read_text())
        depth.save(root/"audit.json", dict(results=report, arms=audits))
        return
    saved = json.loads((root/"summary.json").read_text())
    for group in ("full", "checkpoint"):
        lookup = {(r["pair"],r["arm"]):r for r in audits if r["group"] == group}
        for metric, scale in (("official",1),("subcases",63 if root == OUT else 3)):
            diffs = [(lookup[i,"H1"][metric]-lookup[i,"H0"][metric])/scale for i in range(3)]
            expected = saved[metric]["late" if group == "checkpoint" else group]
            assert expected == dict(differences=diffs,unequal=sum(x != 0 for x in diffs),
                                    mse=statistics.mean(x*x for x in diffs),
                                    mean_absolute=statistics.mean(abs(x) for x in diffs))
    depth.save(root/"audit.json",dict(results=saved,arms=audits))


if __name__ == "__main__":
    for directory in (OUT,OUT.with_name(OUT.name+"-calendar")):
        audit(directory)
