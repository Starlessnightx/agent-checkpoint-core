"""Collect independently launched arms for the predefined checkpoint depth comparison."""
import json

from forkevo_tbench2_depth import ARMS, OUT, save, summary


def main():
    expected = [f"{group}-{index}-{arm}" for group, size in
                (("reference", 4), ("early", 3), ("late", 3))
                for index in range(size) for arm in ARMS]
    rows, missing = [], []
    for name in expected:
        path = OUT / "outcomes" / (name + ".json")
        if path.exists():
            rows.append(json.loads(path.read_text()))
        else:
            missing.append(name)
    if missing:
        print(f"{len(rows)}/20 scored. Missing: {', '.join(missing)}")
        return
    for i in range(3):
        for group in ("early", "late"):
            pair = [r for r in rows if (r["group"], r["index"]) == (group, i)]
            assert len({r["source_checkpoint"] for r in pair}) == 1
    save(OUT / "arms.json", rows)
    save(OUT / "summary.json", summary(rows))


if __name__ == "__main__":
    main()
