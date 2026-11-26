"""Measure how often repeated suffixes disagree at two points on one trace."""
import json
import os
import random
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import forkevo_null_scale as scale

OUT = scale.OUT.with_name("forkevo-fixed-prefix")
NAME = "schemelike-metacircular-eval"
N = 12


def main():
    prior = scale.OUT
    OUT.mkdir(parents=True, exist_ok=True)
    task_path = OUT/"tasks"
    if not task_path.exists():
        task_path.symlink_to(prior/"tasks", target_is_directory=True)
    anchor = json.loads((prior/"units"/f"{NAME}-06.json").read_text())["arms"]["A"]
    store = Path(anchor["store"])
    points = {n["model_call_count"]:n["id"] for n in scale.Repository(store).ancestors(anchor["checkpoint"])
              if n["resume_phase"] == "next_query"}
    selected = {3:points[3],9:points[9]}
    scale.OUT = OUT
    scale.save(OUT/"design.json",dict(task=NAME,source=anchor,checkpoints=selected,repeats=N))
    docker = Path.home()/".docker"
    jobs = [(depth,i) for depth in selected for i in range(N)]
    random.Random(72721).shuffle(jobs)
    with tempfile.TemporaryDirectory(prefix="forkevo-fixed-docker-") as temp, ThreadPoolExecutor(max_workers=12) as pool:
        cfg = json.loads((docker/"config.json").read_text())
        cfg.pop("proxies",None)
        (Path(temp)/"config.json").write_text(json.dumps(cfg))
        for name in ("cli-plugins","contexts"):
            if (docker/name).exists():
                (Path(temp)/name).symlink_to(docker/name)
        os.environ.update(DOCKER_CONFIG=temp, DOCKER_DEFAULT_PLATFORM="linux/amd64")
        pending = {pool.submit(scale.attempt, NAME, i, f"cp{depth}", selected[depth], store):(depth,i)
                   for depth,i in jobs}
        rows = []
        for job in as_completed(pending):
            d,i = pending[job]
            row = dict(depth=d,index=i,source_checkpoint=selected[d],**job.result())
            if "reward" in row:
                repo=scale.Repository(Path(row["store"]))
                state=repo.load_agent(row["checkpoint"])
                source=repo.load_agent(selected[d])
                assert state["config"]==source["config"] and state["messages"][:len(source["messages"])]==source["messages"]
            rows.append(row)
            scale.save(OUT/"rows.json", rows)
            print(d,i,row.get("reward"),flush=True)
    stats={}
    for depth in selected:
        scores = [r["reward"] for r in rows if r["depth"]==depth and "reward" in r]
        size=len(scores)
        passed=sum(scores)
        stats[depth]=dict(valid=size,passed=passed,variance=statistics.variance(scores) if size>1 else None,
                          disagreement=2*passed*(size-passed)/(size*(size-1)) if size>1 else None)
    scale.save(OUT/"summary.json",stats)


if __name__=="__main__":
    main()
