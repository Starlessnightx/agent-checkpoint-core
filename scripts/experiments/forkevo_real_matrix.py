"""Execute the predeclared real Harbor comparison matrix after baseline collection."""
import json
import fcntl
import os
import random
import subprocess
import sys
from pathlib import Path

import yaml

from forkevo_real_baselines import OUT
from forkevo_real_intervention import GUIDANCE
from minisweagent.mini_checkpoint.harbor_runner import run
from minisweagent.models.litellm_model import LitellmModelConfig
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import atomic_json

POLICIES = ("baseline", "error-only", "always")


def baseline_results():
    return json.loads((OUT / "baseline-status.json").read_text())


def trial(name, phase, task, config=None, **kwargs):
    output = OUT / phase / name
    result = output / "checkpoint-evaluation.json"
    if result.exists():
        return json.loads(result.read_text())
    try:
        return run(task=Path(task["path"]), store=OUT / "store", output=output,
                   config=config, every=2 if phase == "fork" else 10_000, **kwargs)
    except (ValueError, RuntimeError, OSError) as error:
        return {"status": "failed", "error_type": type(error).__name__, "message": str(error)}


def full_config(entry, policy, name):
    if policy == "baseline":
        return Path(entry["config"])
    cfg = yaml.safe_load(Path(entry["config"]).read_text())
    default = LitellmModelConfig.model_fields["observation_template"].default
    guidance = GUIDANCE
    if policy == "error-only":
        guidance = "{% if output.returncode != 0 or output.exception_info %}" + GUIDANCE + "{% endif %}"
    cfg["model"]["observation_template"] = default + "\n" + guidance
    output = OUT / f"{name}-{policy}.yaml"
    output.write_text(yaml.safe_dump(cfg))
    return output


def main():
    cohort = json.loads((OUT / "cohort.json").read_text())
    baselines = baseline_results()
    if not os.getenv("FORKEVO_MATRIX_TASK") and len(baselines) != len(cohort):
        raise ValueError("Baseline collection is still in progress")
    repo = Repository(OUT / "store")
    target = os.getenv("FORKEVO_MATRIX_TASK")
    parts = OUT / "matrix-parts"
    parts.mkdir(exist_ok=True)
    aggregate = {}
    for name, entry in cohort.items():
        if entry["split"] != "development" or (target and name != target):
            continue
        part = parts / f"{name}.json"
        with (parts / f"{name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not part.exists():
                atomic_json(part, execute_task(name, entry, baselines[name], repo))
            aggregate.update(json.loads(part.read_text()))
    if not target:
        atomic_json(OUT / "matrix-status.json", aggregate)


def execute_task(name, entry, baseline, repo):
    status = {}
    # Independent full-run evidence and reference use separate attempts.
    full_order = [(policy, rep) for policy in POLICIES for rep in range(4)]
    random.Random(f"full:{name}:71").shuffle(full_order)
    for policy, rep in full_order:
        config = full_config(entry, policy, name)
        key = f"{name}/{policy}/full/{rep}"
        status[key] = trial(f"{name}-{policy}-{rep}", "full", entry, config)
        atomic_json(OUT / "matrix-parts" / f"{name}.progress.json", status)
    result = baseline
    head = result.get("checkpoint_id")
    if not head:
        return status
    nodes = [r for r in reversed(repo.ancestors(head)) if r["resume_phase"] == "next_query"]
    if not nodes:
        return status
    points = list(dict.fromkeys(nodes[i]["id"] for i in (0, len(nodes)//2, len(nodes)-1)))
    head_state = repo.load_agent(head)
    errors = [i for i, m in enumerate(head_state["messages"]) if m["role"] == "tool"
              and m.get("extra", {}).get("returncode") not in (None, 0)]
    if errors:
        before = [n["id"] for n in nodes if n["audit_cursor"] <= errors[-1]]
        if before and before[-1] not in points:
            points.append(before[-1])
    point_set = set(points)
    points = [n["id"] for n in nodes if n["id"] in point_set]
    for cp in points:
        arms = [(policy, rep) for policy in POLICIES for rep in range(2)]
        random.Random(f"fork:{name}:{cp}:71").shuffle(arms)
        for policy, rep in arms:
            key = f"{name}/{policy}/{cp}/{rep}"
            output = OUT/"fork"/f"{name}-{cp}-{policy}-{rep}"
            report = output/"checkpoint-evaluation.json"
            if report.is_file():
                status[key] = json.loads(report.read_text())
                atomic_json(OUT/"matrix-parts"/f"{name}.progress.json", status)
                continue
            config = None
            opts = {"checkpoint": cp, "tail_policy": "discard-in-isolated-clone"}
            if policy != "baseline":
                config = OUT / f"{cp}-{policy}.yaml"
                opts["intervention"] = subprocess.check_output(
                    [sys.executable, str(Path(__file__).with_name("forkevo_real_intervention.py")),
                     str(OUT/"store"), cp, policy, str(config)], text=True,
                    env=os.environ | {"PYTHONPATH": str(OUT/"harness/candidate/src")}).strip().splitlines()[-1]
                command = [
                    sys.executable, "-m", "minisweagent.mini_checkpoint.cli", "tree", "harbor",
                    "--task", entry["path"], "--store", str(OUT/"store"), "--checkpoint", cp,
                    "--config", str(config), "--intervention", opts["intervention"],
                    "--tail-policy", "discard-in-isolated-clone",
                    "--output", str(OUT/"fork"/f"{name}-{cp}-{policy}-{rep}"), "--every", "2",
                ]
                subprocess.run(command, env=os.environ | {"PYTHONPATH": str(OUT/"harness/candidate/src")})
                path = Path(command[-3]) / "checkpoint-evaluation.json"
                status[key] = json.loads(path.read_text()) if path.exists() else {"status":"failed"}
            else:
                status[key] = trial(f"{name}-{cp}-{policy}-{rep}", "fork", entry, config, **opts)
            atomic_json(OUT/"matrix-parts"/f"{name}.progress.json", status)
    return status


if __name__ == "__main__":
    main()
