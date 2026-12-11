"""Test whether a shared prefix reduces false differences under identical Harnesses."""
import json
import os
import random
import statistics
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import forkevo_tbench2_depth as depth

OUT = depth.OUT.with_name("forkevo-tbench2-null")


def main():
    global OUT
    if "--calendar" in sys.argv:
        OUT = OUT.with_name(OUT.name + "-calendar")
        depth.NAME = "constraints-scheduling"
        depth.score = calendar_score
    depth.OUT = OUT
    depth.HINT = "{% if false %}\nA null trial always uses the unchanged Harness.\n{% endif %}"
    config = (depth.PILOT / f"{depth.NAME}.yaml").read_text()
    for folder in ("outcomes", "stores"):
        (OUT / folder).mkdir(exist_ok=True)
    for arm in depth.ARMS:
        (OUT / f"{arm}.yaml").write_text(config)

    # Both branch labels must restore H0, including its original template.
    configure = depth.configuration
    depth.configuration = lambda store, cp, arm, path: configure(store, cp, "H0", path)
    sources = {i: depth.donor(i, 6) if depth.NAME == "schemelike-metacircular-eval" else calendar_donor(i)
               for i in range(3)}
    if depth.NAME == "constraints-scheduling":
        execute = depth.execute
        depth.execute = lambda job: execute(("early", *job[1:])) if job[0] == "late" else execute(job)
    jobs = [(group, i, arm, *(sources[i] if group == "late" else (None, None)))
            for group in ("full", "late") for i in range(3) for arm in depth.ARMS]
    random.Random(29202).shuffle(jobs)
    docker = Path.home() / ".docker"
    with tempfile.TemporaryDirectory(prefix="forkevo-null-docker-") as temp, ThreadPoolExecutor(max_workers=12) as pool:
        cfg = json.loads((docker / "config.json").read_text())
        cfg.pop("proxies", None)
        (Path(temp) / "config.json").write_text(json.dumps(cfg))
        for name in ("cli-plugins", "contexts"):
            if (docker / name).exists():
                (Path(temp) / name).symlink_to(docker / name)
        os.environ.update(DOCKER_CONFIG=temp, DOCKER_DEFAULT_PLATFORM="linux/amd64")
        rows = list(pool.map(depth.execute, jobs))
    for row in rows:
        if row["group"] == "early":
            row["group"] = "late"
    depth.save(OUT / "arms.json", rows)
    if any("official" not in row for row in rows):
        return
    result = {}
    for metric, scale in (("official", 1), ("subcases", 63 if depth.NAME.startswith("schemelike") else 3)):
        groups = {}
        for group in ("full", "late"):
            lookup = {(r["index"], r["arm"]): r for r in rows if r["group"] == group}
            pairs = [(lookup[i, "H0"], lookup[i, "H1"]) for i in range(3)]
            assert all(a["source_checkpoint"] == b["source_checkpoint"] for a, b in pairs)
            differences = [(b[metric] - a[metric]) / scale for a, b in pairs]
            groups[group] = dict(differences=differences, unequal=sum(x != 0 for x in differences),
                                 mse=statistics.mean(x*x for x in differences),
                                 mean_absolute=statistics.mean(abs(x) for x in differences))
        result[metric] = groups
    depth.save(OUT / "summary.json", result)


def calendar_donor(index):
    name = f"constraints-scheduling-{index}"
    store = depth.PILOT / "stores" / name
    report = json.loads((depth.PILOT / "trials" / name / "checkpoint-evaluation.json").read_text())
    repo = depth.Repository(store)
    checkpoint, = [n["id"] for n in repo.ancestors(report["checkpoint_id"])
                   if n["model_call_count"] == 3 and n["resume_phase"] == "next_query"]
    return store, checkpoint


def calendar_score(report):
    counts = report.get("score", {}).get("summary", {})
    if report.get("status") != "completed" or counts.get("tests") != 3:
        raise ValueError("No valid calendar verifier results")
    reward = report["score"]["rewards"]["reward"]
    assert reward == int(counts["passed"] == 3)
    return dict(official=reward, subcases=counts["passed"], checkpoint=report["checkpoint_id"],
                output=report["output"])


if __name__ == "__main__":
    main()
