"""Compare independent and checkpoint-paired Harness effects on an official task."""
import json
import os
import random
import re
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from minisweagent.mini_checkpoint.agent_adapter import revision
from minisweagent.mini_checkpoint.harbor_runner import run
from minisweagent.models.litellm_model import LitellmModelConfig
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.tree_cli import configured, make_model, revision_manifest

ROOT = Path(__file__).resolve().parents[2] / "benchmark_runs"
PILOT = ROOT / "forkevo-tbench2"
OUT = ROOT / "forkevo-tbench2-paired"
NAME = "schemelike-metacircular-eval"
N = 4
PATCH = (
    "{% if n_model_calls == 4 %}\n"
    "Before submitting, compare behavior on several representative inputs with the existing "
    "reference implementation. Include boundary cases and any nested execution required by "
    "the task. Check output and errors as well as the exit status.\n{% endif %}"
)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def run_one(group, index, arm, *, checkpoint=None, intervention=None, config=None):
    output = OUT / "trials" / f"{group}-{index}-{arm}"
    store = OUT / "stores" / (f"{group}-{index}" if group == "checkpoint" else f"{group}-{index}-{arm}")
    marker = output / "checkpoint-evaluation.json"
    if marker.exists():
        report = json.loads(marker.read_text())
    else:
        report = run(task=PILOT / "tasks" / NAME, store=store, output=output,
                     config=config, checkpoint=checkpoint, intervention=intervention,
                     tail_policy="discard-in-isolated-clone" if checkpoint else "reject", every=3)
    # At a task budget limit, score the saved terminal snapshot with the same verifier.
    if report["status"] != "completed" and report.get("checkpoint_id"):
        repo = Repository(store)
        state = repo.load_agent(report["checkpoint_id"])
        status = state["messages"][-1].get("extra", {}).get("exit_status")
        if status in {"LimitsExceeded", "TimeExceeded"}:
            verified = output.with_name(output.name + "-budget-verifier")
            marker = verified / "checkpoint-evaluation.json"
            report = (json.loads(marker.read_text()) if marker.exists() else
                      run(task=PILOT / "tasks" / NAME, store=store, output=verified,
                          checkpoint=report["checkpoint_id"], verify_only=True))
    print(group, index, arm, report["status"], report.get("score", {}).get("rewards"), flush=True)
    return report, store


def score(report):
    log = Path(report["output"]) / "verifier/test-stdout.txt"
    matches = re.findall(r"Summary: (\d+) passed, (\d+) failed out of (\d+) tests",
                         log.read_text(errors="replace")) if log.exists() else []
    if report["status"] != "completed" or not matches:
        raise ValueError(f"No valid official verifier subcase report: {report['output']}")
    passed, failed, total = map(int, matches[-1])
    assert passed + failed == total == 63
    reward = report["score"]["rewards"]["reward"]
    assert reward == int(passed == total)
    return dict(official=reward, subcases=passed, checkpoint=report["checkpoint_id"], output=report["output"])


def source(report, store):
    repo = Repository(store)
    points = [node for node in repo.ancestors(report["checkpoint_id"])
              if node["resume_phase"] == "next_query" and node["model_call_count"] == 3]
    assert len(points) == 1
    node = points[0]
    state = repo.load_agent(node["id"])
    assert state["n_calls"] == 3
    settings = dict(state["model_state"]["config"])
    settings["observation_template"] += PATCH
    model_type = state["model_state"]["type"]
    model = make_model(settings, model_type)
    environment = state["config"]["environment"] | {"image": repo.base(node["base_id"])["contract"]["image_id"]}
    effective = configured(model, state["config"]["agent"], environment)
    target = repo.create_revision(revision_manifest(effective))
    changes = repo.differences({"config": state["config"], "revision": state["revision"]},
                               {"config": effective, "revision": revision()})
    change = repo.create_intervention(node["revision_id"], target, changes, "Single verification reminder after call four")
    config = OUT / f"fork-{store.name}.yaml"
    config.write_text(yaml.safe_dump({"model": settings | {"model_class": model_type}}))
    return node["id"], change, config


def summarize(rows):
    rng = random.Random(20261120)
    result = {}
    for metric, scale in (("official", 1), ("subcases", 63)):
        values = {group: [(row["H1"][metric] - row["H0"][metric]) / scale
                          for row in rows if row["group"] == group]
                  for group in ("reference", "full", "checkpoint")}
        ref = statistics.mean(values["reference"])
        methods = {group: dict(differences=items, effect=statistics.mean(items),
                               mse=statistics.mean((x-ref)**2 for x in items))
                   for group, items in values.items()}
        boot = []
        for _ in range(5000):
            target = statistics.mean(rng.choices(values["reference"], k=N))
            full, fork = [statistics.mean((x-target)**2 for x in rng.choices(values[group], k=N))
                          for group in ("full", "checkpoint")]
            boot.append(full - fork)
        result[metric] = dict(reference=ref, methods=methods,
                              mse_improvement=methods["full"]["mse"] - methods["checkpoint"]["mse"],
                              mse_improvement_ci95=sorted(boot)[125:4876:4750])
    return result


def experiment(pool):
    full_configs = {arm: OUT / f"{arm}.yaml" for arm in ("H0", "H1")}
    baseline = yaml.safe_load((PILOT / f"{NAME}.yaml").read_text())
    full_configs["H0"].write_text(yaml.safe_dump(baseline))
    baseline["model"]["observation_template"] = LitellmModelConfig.model_fields[
        "observation_template"].default + PATCH
    full_configs["H1"].write_text(yaml.safe_dump(baseline))
    plans = [(group, index, arm) for group in ("reference", "full") for index in range(N) for arm in ("H0", "H1")]
    plans += [("checkpoint", i, "prefix") for i in range(N)]
    random.Random(8859).shuffle(plans)
    pending = {pool.submit(run_one, group, index, arm, config=full_configs[arm if arm != "prefix" else "H0"]):
               (group, index, arm) for group, index, arm in plans}
    arms, sources, failures = {}, {}, []
    while pending:
        future = next(as_completed(pending))
        group, index, arm = pending.pop(future)
        try:
            report, store = future.result()
            if arm != "prefix":
                arms[group, index, arm] = score(report)
                continue
            checkpoint, change, config = source(report, store)
            sources[index] = checkpoint
            for child in ("H0", "H1"):
                opts = {"config": config, "intervention": change} if child == "H1" else {}
                pending[pool.submit(run_one, group, index, child, checkpoint=checkpoint, **opts)] = group, index, child
        except (ValueError, RuntimeError, OSError) as error:
            failures.append(dict(group=group, index=index, arm=arm, error=str(error)))
            print(failures[-1], flush=True)
    rows = [dict(group=g, index=i, source_checkpoint=sources.get(i) if g == "checkpoint" else None,
                 H0=arms[g,i,"H0"], H1=arms[g,i,"H1"])
            for g in ("reference", "full", "checkpoint") for i in range(N)
            if (g,i,"H0") in arms and (g,i,"H1") in arms]
    save(OUT / "pairs.json", rows)
    save(OUT / "failures.json", failures)
    if not failures and len(rows) == 3*N:
        save(OUT / "summary.json", summarize(rows))


def main():
    docker = Path.home() / ".docker"
    with tempfile.TemporaryDirectory(prefix="forkevo-paired-docker-") as temp, ThreadPoolExecutor(max_workers=8) as pool:
        cfg = json.loads((docker / "config.json").read_text())
        cfg.pop("proxies", None)
        (Path(temp) / "config.json").write_text(json.dumps(cfg))
        for name in ("cli-plugins", "contexts"):
            if (docker / name).exists():
                (Path(temp) / name).symlink_to(docker / name)
        os.environ.update(DOCKER_CONFIG=temp, DOCKER_DEFAULT_PLATFORM="linux/amd64")
        experiment(pool)


if __name__ == "__main__":
    main()
