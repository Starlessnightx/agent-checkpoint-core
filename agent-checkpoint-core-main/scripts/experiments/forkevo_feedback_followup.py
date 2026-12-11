"""Compare feedback formats on synthetic ambiguous-write recovery."""
import json
import random
from concurrent.futures import ThreadPoolExecutor

from forkevo_model_pilot import OUT, call

LABELS = ("K", "M", "P", "T")
ARMS = ("scalar", "trace", "paired")


def execute(checkpoint, action):
    # The checkpoint is after the first write returned an ambiguous receipt.
    rows = list(checkpoint["rows"])
    if action == "retry":
        rows.append(checkpoint["target"])
    return int(rows == [checkpoint["target"]] and checkpoint["downstream_ok"])


def fixture(tag, committed, healthy, target):
    return dict(tag=tag, rows=[target] if committed else [],
                target=target, downstream_ok=healthy)


def experiment(seed, arm):
    rng = random.Random(seed)
    retry_tags = set(rng.sample(LABELS, 2))
    trace = []
    for tag in LABELS:
        for i in range(4):
            cp = fixture(tag, tag not in retry_tags, i < 2, f"dev-{seed}-{tag}-{i}")
            trace.extend(dict(tag=tag, action=action, reward=execute(cp, action), pair=f"{tag}-{i}")
                         for action in ("retry", "keep"))
    rates = {action: sum(r["reward"] for r in trace if r["action"] == action) / 16
             for action in ("retry", "keep")}
    feedback = []
    if arm != "scalar":
        feedback = [r | {"pair": r["pair"] if arm == "paired" else "unknown"} for r in trace]
        random.Random(seed + 500).shuffle(feedback)
    prompt = (
        "Design a recovery policy for a local append-only tool that returned an ambiguous receipt. "
        "You cannot inspect the file at decision time. The only available feature is the opaque receipt tag "
        "K, M, P or T. Tag meanings are stable within this experiment but arbitrary. "
        "A retry can repair a missing write or duplicate an already committed write. "
        "A downstream validation failure can independently cause reward 0. "
        "Return only JSON with key retry_tags containing a list of the tags on which to retry. "
        "Pairs with the same known ID share the exact same checkpoint. Unknown IDs convey no grouping. "
        f"Aggregate rewards {json.dumps(rates)}. Observations {json.dumps(feedback)}"
    )
    answer = call(f"followup-{seed}-{arm}", prompt)
    tags = answer.get("retry_tags") if isinstance(answer, dict) else None
    valid = isinstance(tags, list) and all(tag in LABELS for tag in tags)
    if not valid:
        tags = []
    heldout = [fixture(tag, tag not in retry_tags, i % 5 != 0, f"test-{seed}-{tag}-{i}")
               for tag in LABELS for i in range(20)]
    rewards = [execute(cp, "retry" if cp["tag"] in tags else "keep") for cp in heldout]
    return dict(seed=seed, arm=arm, expected_retry_tags=sorted(retry_tags),
                predicted_retry_tags=sorted(set(tags)), valid=valid, oracle_matches=set(tags) == retry_tags,
                successes=sum(rewards), episodes=len(heldout), ceiling=64)


def main():
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda args: experiment(*args),
                             [(seed, arm) for seed in range(170, 178) for arm in ARMS]))
    assert len(rows) == 24
    (OUT / "feedback-followup.json").write_text(json.dumps(rows, indent=2))
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        print(arm, sum(r["oracle_matches"] for r in subset), sum(r["successes"] for r in subset),
              sum(r["episodes"] for r in subset))


if __name__ == "__main__":
    main()
