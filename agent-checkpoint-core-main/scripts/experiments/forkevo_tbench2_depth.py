"""Evaluate early and late forks using the same late Harness intervention."""
import json
import os
import random
import shutil
import statistics
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from forkevo_tbench2_paired import (
    NAME, OUT as PRIOR, PATCH, PILOT, LitellmModelConfig, Repository, configured,
    make_model, revision, revision_manifest, run, save, score,
)

OUT = PRIOR.with_name("forkevo-tbench2-depth")
HINT = PATCH.replace("n_model_calls == 4", "n_model_calls == 7")
ARMS = ("H0", "H1")


def donor(index, depth):
    marker = PRIOR / "trials" / f"checkpoint-{index}-prefix/checkpoint-evaluation.json"
    endpoint = json.loads(marker.read_text())["checkpoint_id"]
    path = PRIOR / "stores" / f"checkpoint-{index}"
    repo = Repository(path)
    node, = [node for node in repo.ancestors(endpoint)
             if node["resume_phase"] == "next_query" and node["model_call_count"] == depth]
    return path, node["id"]


def configuration(store, checkpoint, arm, path):
    repo = Repository(store)
    node = repo.get_checkpoint(checkpoint)
    state = repo.load_agent(checkpoint)
    mode = state["model_state"]["type"]
    options = state["model_state"]["config"]
    if arm == "H1":
        options["observation_template"] += HINT
    model = make_model(options, mode)
    environment = state["config"]["environment"] | {"image": repo.base(node["base_id"])["contract"]["image_id"]}
    effective = configured(model, state["config"]["agent"], environment)
    changes = repo.differences({"config": state["config"], "revision": state["revision"]},
                               {"config": effective, "revision": revision()})
    if not changes:
        return {}
    target = repo.create_revision(revision_manifest(effective))
    intervention = repo.create_intervention(node["revision_id"], target, changes, f"Depth pilot {arm}")
    path.write_text(yaml.safe_dump({"model": options | {"model_class": mode}}))
    return dict(intervention=intervention, config=path)


def task_run(output, store, **kwargs):
    marker = output / "checkpoint-evaluation.json"
    if marker.exists():
        return json.loads(marker.read_text())
    return run(task=PILOT / "tasks" / NAME, store=store, output=output, every=3, **kwargs)


def execute(job):
    group, i, arm, source, checkpoint = job
    name = f"{group}-{i}-{arm}"
    result = OUT / "outcomes" / (name + ".json")
    if result.exists():
        return json.loads(result.read_text())
    depth = {"early": 3, "late": 6}.get(group)
    failures = []
    for attempt in range(2):
        identifier = f"{name}-{attempt}"
        output, store = (OUT / child / identifier for child in ("trials", "stores"))
        if source is not None and not store.exists():
            shutil.copytree(source, store)
        options = (dict(checkpoint=checkpoint, tail_policy="discard-in-isolated-clone") |
                   configuration(store, checkpoint, arm, OUT / (identifier + ".yaml"))) if checkpoint else {
                       "config": OUT / f"{arm}.yaml"}
        try:
            report = task_run(output, store, **options)
            try:
                scored = score(report)
            except ValueError:
                terminal = report.get("checkpoint_id")
                if not terminal or Repository(store).get_checkpoint(terminal)["resume_phase"] != "terminal":
                    raise
                verified = task_run(output.with_name(output.name + "-verify"), store, checkpoint=terminal,
                                    verify_only=True)
                scored = score(verified)
            native = json.loads((output/"agent/checkpoint-result.json").read_text())
            trajectory = json.loads(Path(native["trajectory"]).read_text())
            messages = trajectory["messages"]
            if checkpoint:
                repo = Repository(store)
                lineage = repo.get_run(native["run_id"])
                assert lineage["source_checkpoint_id"] == checkpoint and lineage["inherited_calls"] == depth
                state = repo.load_agent(checkpoint)
                assert messages[:len(state["messages"])] == state["messages"]
            injections = [j for j,m in enumerate(messages) if HINT.splitlines()[1] in str(m["content"])]
            assert arm == "H1" or not injections
            assert all(sum(m["role"] == "assistant" for m in messages[:j]) == 7 for j in injections)
            row = scored | dict(group=group, index=i, arm=arm, source_checkpoint=checkpoint,
                                attempt=attempt, hints=len(injections), trajectory=native["trajectory"],
                                previous_failures=failures)
            save(result, row)
            print(name, scored["official"], scored["subcases"], attempt, flush=True)
            return row
        except (ValueError, OSError, RuntimeError) as error:
            failures.append(str(error))
            print(name, attempt, str(error), flush=True)
    return dict(group=group, index=i, arm=arm, errors=failures)


def summary(rows):
    rng = random.Random(76307)
    report = {}
    for metric, scale in (("official", 1), ("subcases", 63)):
        vectors = {}
        for group, n in (("reference", 4), ("early", 3), ("late", 3)):
            indexed = {(row["index"], row["arm"]): row[metric] for row in rows if row["group"] == group}
            vectors[group] = [(indexed[i,"H1"] - indexed[i,"H0"])/scale for i in range(n)]
        ref = statistics.mean(vectors["reference"])
        means = {g: statistics.mean(v) for g,v in vectors.items()}
        mse = {g: statistics.mean((x-ref)**2 for x in v) for g,v in vectors.items()}
        boot = []
        paired = list(zip(vectors["early"], vectors["late"]))
        for _ in range(5000):
            target = statistics.mean(rng.choices(vectors["reference"],k=4))
            boot.append(statistics.mean((a-target)**2 - (b-target)**2 for a,b in rng.choices(paired,k=3)))
        report[metric] = dict(differences=vectors, mean=means, mse=mse,
                              variance={g:statistics.variance(v) for g,v in vectors.items()},
                              mse_decrease=mse["early"]-mse["late"], interval95=sorted(boot)[125:4876:4750])
    return report


def main():
    for folder in ("outcomes", "stores"):
        (OUT/folder).mkdir(exist_ok=True,parents=True)
    config = yaml.safe_load((PILOT/f"{NAME}.yaml").read_text())
    if not (OUT/"H0.yaml").exists():
        (OUT/"H0.yaml").write_text(yaml.safe_dump(config))
    config["model"]["observation_template"] = LitellmModelConfig.model_fields["observation_template"].default + HINT
    if not (OUT/"H1.yaml").exists():
        (OUT/"H1.yaml").write_text(yaml.safe_dump(config))
    plans = [(g,i,a) for g,n in (("reference",4),("early",3),("late",3)) for i in range(n) for a in ARMS]
    random.Random(83117).shuffle(plans)
    if len(sys.argv) > 1:
        plans = [job for job in plans if "-".join(map(str, job)) in sys.argv[1:]]
    sources = {(g, i): donor(i, d) for g, d in (("early", 3), ("late", 6)) for i in range(3)}
    jobs = [job + sources.get(job[:2], (None, None)) for job in plans]
    docker = Path.home()/".docker"
    with tempfile.TemporaryDirectory(prefix="forkevo-depth-docker-") as temp, ThreadPoolExecutor(max_workers=12) as pool:
        data = json.loads((docker/"config.json").read_text())
        data.pop("proxies",None)
        (Path(temp)/"config.json").write_text(json.dumps(data))
        for name in ("cli-plugins","contexts"):
            if (docker/name).exists():
                (Path(temp)/name).symlink_to(docker/name)
        os.environ.update(DOCKER_CONFIG=temp, DOCKER_DEFAULT_PLATFORM="linux/amd64")
        results = list(pool.map(execute, jobs))
    if len(results) == 20:
        save(OUT/"arms.json", results)
    if len(results) == 20 and all("official" in row for row in results):
        save(OUT/"summary.json", summary(results))


if __name__ == "__main__":
    main()
