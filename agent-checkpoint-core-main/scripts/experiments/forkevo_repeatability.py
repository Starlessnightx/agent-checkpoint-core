"""Measure model-backed suffix repeatability at fixed checkpoint states."""
import json
from collections import defaultdict

from forkevo_model_pilot import AUDIT, OUT, POLICIES, execute, parallel


def trial(checkpoint, policy, repeat):
    label = f"repeatability-{checkpoint['source'].replace('/', '-')}-{policy}-{repeat}"
    result = execute(label, checkpoint["state"], policy)
    usage = [json.loads(path.read_text()) for path in AUDIT.glob(label + "-step*.json")]
    return dict(source=checkpoint["source"], policy=policy, repeat=repeat,
                tokens=sum(x["response"]["usage"]["total_tokens"] for x in usage),
                request_seconds=sum(x["seconds"] for x in usage), **result)


def main():
    pilot = json.loads((OUT / "results.json").read_text())
    checkpoints = [cp for cp in pilot["checkpoints"]
                   if cp["source"].split("/")[2] == "0"
                   and cp["state"]["pending"] in ("temporary", "ambiguous")]
    assert len(checkpoints) == 4
    rows = parallel(trial, [(cp, policy, repeat) for cp in checkpoints
                            for policy in POLICIES for repeat in range(6)])
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"], row["policy"]].append(row)
    summary = []
    for (source, policy), runs in groups.items():
        hits = sum(row["reward"] for row in runs)
        summary.append(dict(source=source, policy=policy, wins=hits, trials=len(runs),
                            distinct_traces=len({json.dumps(row["trace"]) for row in runs}),
                            disagreement=2 * hits * (len(runs)-hits) / (len(runs)*(len(runs)-1))))
    deltas = []
    for cp in checkpoints:
        source = cp["source"]
        base = groups[source, "baseline"]
        for policy in POLICIES[1:]:
            candidate = groups[source, policy]
            delta = [b["reward"] - a["reward"] for a,b in zip(base,candidate)]
            deltas.append(dict(source=source, policy=policy, rescue=delta.count(1),
                               harm=delta.count(-1), ties=delta.count(0)))
    data = dict(rows=rows, summary=summary, deltas=deltas)
    (OUT / "repeatability.json").write_text(json.dumps(data, indent=2))
    print(json.dumps(dict(summary=summary, deltas=deltas, tokens=sum(r["tokens"] for r in rows))))


if __name__ == "__main__":
    main()
