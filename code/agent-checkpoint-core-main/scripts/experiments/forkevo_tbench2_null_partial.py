"""Keep invalid endpoints visible and bound the planned known-zero MSE."""
import json
import statistics

from forkevo_tbench2_null import OUT, depth


def summarize(root, subcases):
    file = root / "arms.json"
    if file.exists():
        arms = json.loads(file.read_text())
    else:
        arms = [json.loads(path.read_text()) for path in sorted((root/"outcomes").glob("*.json"))]
        if len(arms) != 12:
            return
        for arm in arms:
            if arm["group"] == "early":
                arm["group"] = "late"
    assert len(arms) == 12
    for i, arm in enumerate(arms):
        if "official" in arm:
            continue
        group = "early" if subcases == 3 and arm["group"] == "late" else arm["group"]
        path = root / "outcomes" / f"{group}-{arm['index']}-{arm['arm']}.json"
        if path.exists():
            arms[i] = json.loads(path.read_text())
    depth.save(root / "arms.json", arms)
    result = {}
    for metric, scale in (("official", 1), ("subcases", subcases)):
        groups = {}
        for group in ("full", "late"):
            lookup = {(r["index"], r["arm"]): r for r in arms if r["group"] == group}
            checked, values, possible = [], [], []
            for i in range(3):
                a, b = (lookup[i, label].get(metric) for label in depth.ARMS)
                checked.append([a, b])
                valid = [v for v in (a, b) if v is not None]
                if len(valid) == 2:
                    diff = (b - a) / scale
                    values.append(diff)
                    possible.append((diff**2, diff**2))
                else:
                    limit = max(valid[0], scale-valid[0])/scale if valid else 1.
                    possible.append((0., limit**2))
            groups[group] = dict(pairs=checked, complete=len(values), differences=values,
                                 unequal=sum(value != 0 for value in values),
                                 mse=statistics.mean([v*v for v in values]) if values else None,
                                 planned_mse_bounds=[statistics.mean(x) for x in zip(*possible)])
        result[metric] = groups
    depth.save(root / "completion-audit.json", result)


if __name__ == "__main__":
    for root, count in ((OUT, 63), (OUT.with_name(OUT.name+"-calendar"), 3)):
        summarize(root, count)
