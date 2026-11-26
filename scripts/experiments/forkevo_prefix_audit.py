"""Recheck prefix-control trial inputs, restored state and verifier outputs."""
import csv
import json

from forkevo_prefix_control import MODEL, N_BATCHES, OUT, save, summarize


def main() -> None:
    refs = []
    for index in range(16):
        root = OUT/"reference"/str(index)
        row = json.loads((root/"result.json").read_text())
        assert row["legacy"] == (index % 4 == 0)
        for choice, arms in enumerate(row["outcomes"]):
            for arm, outcome in arms.items():
                verify(root/f"{choice}-{arm}", outcome)
        refs.append(row)
    rows = []
    totals = dict(full_model_calls=0, checkpoint_model_calls=0, full_order_disagreement=0, identical_prompt_pairs=0,
                  identical_prompt_choice_disagreement=0, reordered_choice_disagreement=0)
    for method in ("full", "checkpoint"):
        for batch in range(N_BATCHES):
            for index in range(4):
                root = OUT/method/f"{batch:02d}-{index}"
                row = json.loads((root/"result.json").read_text())
                assert (row["method"], row["batch"], row["index"]) == (method, batch, index)
                h0, h1 = (row["arms"][arm]["reward"] for arm in ("H0", "H1"))
                assert row["delta"] == h1-h0
                for arm, outcome in row["arms"].items():
                    work = root/arm
                    verify(work, outcome)
                    key = "shared" if method == "checkpoint" else arm
                    prefix = row["prefixes"][key]
                    settings = json.loads((work/"settings.json").read_text())
                    assert settings["source"] == prefix["selected"]
                    assert settings["header"] == ("sum" if row["legacy"] else "total")
                    assert sorted(prefix["discovery"]["stdout"].splitlines()) == sorted(
                        path.name for path in work.glob("replica-*.csv"))
                    if method == "checkpoint":
                        assert json.loads((work/"conversation.json").read_text()) == prefix
                        snapshot = root/"snapshot"
                        assert all(path.read_bytes() == (work/path.name).read_bytes()
                                   for path in snapshot.iterdir())
                for prefix in row["prefixes"].values():
                    assert MODEL in prefix["response"]["model"]
                    totals[f"{method}_model_calls"] += 1
                if method == "full":
                    p0, p1 = (row["prefixes"][arm] for arm in ("H0", "H1"))
                    divergent = p0["selected"] != p1["selected"]
                    if p0["request"] == p1["request"]:
                        totals["identical_prompt_pairs"] += 1
                        totals["identical_prompt_choice_disagreement"] += divergent
                    else:
                        totals["full_order_disagreement"] += 1
                        totals["reordered_choice_disagreement"] += divergent
                rows.append(row)
    for batch in range(N_BATCHES):
        for index in range(4):
            full = [r for r in rows if (r["batch"], r["index"], r["method"]) == (batch, index, "full")][0]
            checkpoint = [r for r in rows
                          if (r["batch"], r["index"], r["method"]) == (batch, index, "checkpoint")][0]
            assert full["legacy"] == checkpoint["legacy"]
            folders = [OUT/method/f"{batch:02d}-{index}"/arm
                       for method in ("full", "checkpoint") for arm in ("H0", "H1")]
            inputs = [dict((p.name, p.read_bytes()) for p in folder.glob("replica-*.csv")) for folder in folders]
            assert all(item == inputs[0] for item in inputs)
    report = summarize(rows, refs)
    assert report == json.loads((OUT/"summary.json").read_text())
    report["audit"] = totals
    save(OUT/"audited-summary.json", report)
    print(json.dumps(report, indent=2))


def verify(work, outcome):
    actual = list(csv.reader((work/"result.csv").read_text().splitlines()))
    assert actual == outcome["actual"]
    assert (actual == outcome["expected"]) == outcome["reward"]


if __name__ == "__main__":
    main()
