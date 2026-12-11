"""Bound descriptive MSE when only the final reference control has no score."""
import json
import statistics

from forkevo_tbench2_paired import OUT, save


def main():
    observed = json.loads((OUT / "observed-pairs.json").read_text())
    assert observed["missing"] == ["reference-2-H0"]
    pairs = observed["pairs"]
    output = {}
    for metric, scale in (("official", 1), ("subcases", 63)):
        outcomes = []
        for count in range(64):
            missing_h0 = int(count == 63) if metric == "official" else count
            vectors = {group: [(r["H1"][metric] - r["H0"][metric]) / scale for r in pairs
                               if r["group"] == group] for group in ("reference", "full", "checkpoint")}
            vectors["reference"].append((scale - missing_h0) / scale)
            ref = statistics.mean(vectors["reference"])
            mse = {g: statistics.mean((x-ref)**2 for x in vectors[g]) for g in ("full", "checkpoint")}
            outcomes.append(dict(reference=ref, **mse, improvement=mse["full"]-mse["checkpoint"]))
        output[metric] = {k: [min(row[k] for row in outcomes), max(row[k] for row in outcomes)]
                          for k in outcomes[0]}
    save(OUT/"missing-reference-sensitivity.json", output)


if __name__ == "__main__":
    main()
