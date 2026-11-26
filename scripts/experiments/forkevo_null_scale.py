"""Run matched known-zero comparisons on six Terminal-Bench tasks."""
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from forkevo_tbench2_paired import PILOT, Repository, run, save

OUT = PILOT.with_name("forkevo-null-scale")
SOURCE = Path("/private/tmp/forkevo-tbench2")
TASKS = ("schemelike-metacircular-eval", "make-mips-interpreter", "path-tracing",
         "cobol-modernization", "cancel-async-tasks", "log-summary-date-ranges")
REPS = 8


def prepare():
    (OUT/"units").mkdir(exist_ok=True)
    rev = subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True).strip()
    (OUT/"upstream-revision.txt").write_text(rev+"\n")
    cfg = yaml.safe_load((PILOT/"schemelike-metacircular-eval.yaml").read_text())
    for name in TASKS:
        source = SOURCE/name
        task = OUT/"tasks"/name
        if not task.exists():
            shutil.copytree(source, task, ignore=shutil.ignore_patterns("solution"))
            spec = task/"task.toml"
            spec.write_text(spec.read_text().replace("artifacts = []", 'artifacts = ["/app/"]', 1))
        assert (source/"instruction.md").read_bytes() == (task/"instruction.md").read_bytes()
        assert all(p.read_bytes() == (task/p.relative_to(source)).read_bytes()
                   for p in (source/"tests").rglob("*") if p.is_file())
        env = tomllib.loads((task/"task.toml").read_text())["environment"]
        cfg["environment"]["run_args"] = ["--rm", f"--cpus={env.get('cpus', 1)}",
                                          f"--memory={env.get('memory_mb', 2048)}m", "--network=none"]
        (OUT/f"{name}.yaml").write_text(yaml.safe_dump(cfg))


def launch(name, i, arm, attempt, source=None, store=None, *, verify=False):
    key = f"scale-{name}-{i:02d}-{arm}-{attempt}"
    output = OUT/"trials"/key
    marker = output/"checkpoint-evaluation.json"
    if marker.exists():
        return json.loads(marker.read_text()), store
    if output.exists():
        raise ValueError(f"Unresolved existing attempt: {output}")
    if not verify:
        target = OUT/"stores"/key
        if source:
            if not target.exists():
                shutil.copytree(store, target)
        store = target
    return run(task=OUT/"tasks"/name, store=store, output=output,
               config=None if source else OUT/f"{name}.yaml", checkpoint=source,
               verify_only=verify, tail_policy="discard-in-isolated-clone" if source else "reject", every=3), store


def grade(report):
    score = report.get("score", {})
    summary = score.get("summary", {})
    if report["status"] != "completed" or not summary.get("tests"):
        return None
    reward = (score.get("rewards") or {}).get("reward")
    if reward not in (0, 1):
        return None
    return reward


def attempt(name, i, arm, source=None, store=None):
    errors = []
    for n in range(2):
        try:
            report, used = launch(name, i, arm, n, source, store)
            # On resume, recover the store path for the recorded execution.
            used = OUT/"stores"/f"scale-{name}-{i:02d}-{arm}-{n}"
            reward = grade(report)
            checkpoint = report.get("checkpoint_id")
            repo = Repository(used)
            points = repo.ancestors(checkpoint) if checkpoint else []
            if reward is None and points and points[0]["resume_phase"] == "terminal":
                verified, _ = launch(name, i, arm+"-verify", n, checkpoint, used, verify=True)
                reward = grade(verified)
            if reward is not None:
                return dict(reward=reward, checkpoint=checkpoint, store=str(used), attempt=n,
                            calls=points[0]["model_call_count"], errors=errors)
            errors.append(dict(output=report["output"],status=report["status"],score=report["score"]))
        except (ValueError, OSError, RuntimeError) as exc:
            errors.append(str(exc))
    return dict(errors=errors)


def unit(name, i):
    path = OUT/"units"/f"{name}-{i:02d}.json"
    if path.exists():
        return json.loads(path.read_text())
    arms = {}
    order = ("A","B") if i%2 == 0 else ("B","A")
    for arm in order:
        arms[arm] = attempt(name, i, arm)
    anchor = arms["A"]
    if "reward" in anchor:
        store = Path(anchor["store"])
        points = Repository(store).ancestors(anchor["checkpoint"])
        for d in ((3,6) if i%2 == 0 else (6,3)):
            ids=[c["id"] for c in points if c["resume_phase"]=="next_query" and c["model_call_count"]==d]
            if ids:
                arms[str(d)] = attempt(name, i, f"cp{d}", ids[0], store)
    row = dict(task=name, index=i, arms=arms)
    save(path,row)
    print(name,i,{key:value.get("reward") for key,value in arms.items()},flush=True)
    return row


def summarize(rows):
    result={}
    for name in TASKS:
        units=[r["arms"] for r in rows if r["task"]==name]
        sizes={}
        for label, keys in (("early_vs_full", ("B","3")), ("late_vs_full",("B","6")),
                            ("late_vs_early",("3","6")), ("all_three",("B","3","6"))):
            matched=[a for a in units if all("reward" in a.get(k,{}) for k in ("A",*keys))]
            sizes[label]=dict(n=len(matched),mse={k:statistics.mean(
                (a[k]["reward"]-a["A"]["reward"])**2 for a in matched) if matched else None for k in keys})
        result[name]=dict(scheduled=REPS,completed=len(units),arm_valid={
            k:sum("reward" in a.get(k,{}) for a in units) for k in ("A","B","3","6")},comparisons=sizes)
    return result


def main():
    prepare()
    docker = Path.home()/".docker"
    with tempfile.TemporaryDirectory(prefix="forkevo-scale-docker-") as temp, ThreadPoolExecutor(max_workers=12) as pool:
        cfg=json.loads((docker/"config.json").read_text())
        cfg.pop("proxies",None)
        (Path(temp)/"config.json").write_text(json.dumps(cfg))
        for name in ("cli-plugins","contexts"):
            if (docker/name).exists():
                (Path(temp)/name).symlink_to(docker/name)
        os.environ.update(DOCKER_CONFIG=temp, DOCKER_DEFAULT_PLATFORM="linux/amd64")
        pending = [pool.submit(unit,name,i) for i in range(REPS) for name in TASKS]
        rows=[]
        for future in as_completed(pending):
            rows.append(future.result())
            save(OUT/"progress.json",summarize(rows))
    save(OUT/"summary.json",summarize(rows))


if __name__ == "__main__":
    main()
