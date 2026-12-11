"""Expand the repair experiment: propose + rollout new strategies on target
tasks, then hand off to postprocess_finished.py (swebench eval) and
score_all_evaluated.py (reward scoring).

Targets:
  - 3 untouched tasks (pylint, pytest, scikit-learn): existing 3 focuses -> strategy-001..003
  - 4 unresolved tasks (astropy, seaborn, flask, requests): 2 new focuses -> strategy-004..005
Run via run_expand.sh which sources the global mini config and maps OPENAI_* -> BINGXING_*.
"""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/bwren/agent_checkpoint")
TRAINING = ROOT / "training"
VENV = str(ROOT / ".venv/bin/python")
SWE_PY = "/home/bwren/miniconda3/envs/swe/bin/python"
FRAMEWORK = str(ROOT / "agent-checkpoint-core-main")
DATASET = str(ROOT / "data/lite-10.jsonl")
LOG = ROOT / "expand_experiment.log"

TARGETS = [
    ("pylint-dev__pylint-5859", 1, 3),
    ("pytest-dev__pytest-11143", 1, 3),
    ("scikit-learn__scikit-learn-10297", 1, 3),
    ("astropy__astropy-12907", 4, 2),
    ("mwaskom__seaborn-2848", 4, 2),
    ("pallets__flask-4045", 4, 2),
    ("psf__requests-1963", 4, 2),
]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def run(cmd, cwd=TRAINING, env=None, timeout=3000):
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


def propose(task, start, count, env):
    cmd = [VENV, str(TRAINING / "experiments/propose_lite10_repairs.py"), "--root", str(ROOT),
           "--dataset", DATASET, "--instance", task, "--version-prefix", "strategy-",
           "--count", str(count), "--start-index", str(start), "--framework-source", FRAMEWORK]
    p = run(cmd, env=env, timeout=900)
    log(f"propose {task} start={start} count={count}: rc={p.returncode}"
        + (f" stderr={p.stderr[-300:]}" if p.stderr else ""))
    return p.returncode == 0


def rollout(task, version, source_step, env):
    vroot = ROOT / "tasks" / task / "repairs" / version
    if (vroot / "run" / "run-summary.json").exists():
        log(f"rollout {task}/{version}: skip (run-summary exists)")
        return True
    (vroot / "run").mkdir(parents=True, exist_ok=True)
    cmd = [VENV, str(TRAINING / "experiments/run_repair_from_checkpoint.py"), "--root", str(ROOT),
           "--dataset", DATASET, "--instance", task, "--version", version,
           "--framework-source", FRAMEWORK, "--source-step", str(source_step)]
    penv = dict(env)
    penv["PYTHONPATH"] = str(vroot / "agent-framework/src") + ":" + str(TRAINING)
    p = run(cmd, env=penv, timeout=3600)
    (vroot / "run/runner.log").write_text(
        (p.stdout or "") + "\n--STDERR--\n" + (p.stderr or ""), encoding="utf-8")
    summary = json.loads((vroot / "run/run-summary.json").read_text()) if (vroot / "run/run-summary.json").exists() else {}
    log(f"rollout {task}/{version}: rc={p.returncode} status={summary.get('status')}"
        + (f" stderr={p.stderr[-200:]}" if p.returncode and p.stderr else ""))
    return p.returncode == 0


def new_versions(task, start, count):
    out = []
    for v in sorted((ROOT / "tasks" / task / "repairs").glob("strategy-*")):
        if not (v / "strategy.json").exists():
            continue
        try:
            num = int(v.name.split("-")[1])
        except ValueError:
            continue
        if start <= num < start + count:
            out.append((v.name, json.loads((v / "strategy.json").read_text()).get("source_step_id", 1)))
    return out


def main():
    env = dict(os.environ)
    log("==== PHASE 1: propose + rollout ====")
    for task, start, count in TARGETS:
        log(f"---- {task} (start={start} count={count}) ----")
        try:
            propose(task, start, count, env)
        except Exception as e:
            log(f"propose {task} FAILED: {e}")
            continue
        for version, step in new_versions(task, start, count):
            try:
                rollout(task, version, step, env)
            except Exception as e:
                log(f"rollout {task}/{version} FAILED: {e}")

    log("==== PHASE 2: postprocess (swebench eval + analysis) ====")
    postenv = dict(env)
    postenv["PYTHONPATH"] = str(TRAINING)
    p = run([SWE_PY, str(TRAINING / "experiments/postprocess_finished.py")], cwd=str(ROOT),
            env=postenv, timeout=7200)
    log(f"postprocess rc={p.returncode}" + (f" stderr={p.stderr[-300:]}" if p.stderr else ""))

    log("==== PHASE 3: score all evaluated ====")
    p = run([VENV, str(TRAINING / "experiments/score_all_evaluated.py")], env=postenv, timeout=1800)
    log(f"score_all rc={p.returncode}" + (f" stderr={p.stderr[-200:]}" if p.stderr else ""))

    log("==== PHASE 4: regenerate summaries ====")
    p = run([VENV, str(TRAINING / "experiments/regenerate_summaries.py")], env=postenv, timeout=300)
    log(f"regenerate rc={p.returncode}")

    log("==== ALL DONE ====")


if __name__ == "__main__":
    main()
