"""Repeat official Terminal-Bench tasks with the same checkpoint-enabled agent."""
import json
import os
import shutil
import subprocess
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from minisweagent.mini_checkpoint.harbor_runner import run

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("/private/tmp/forkevo-tbench2-sparse")
OUT = ROOT / "benchmark_runs/forkevo-tbench2"
TASKS = ("constraints-scheduling", "schemelike-metacircular-eval")


def prepare() -> None:
    revision = subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True).strip()
    (OUT / "upstream-revision.txt").write_text(revision + "\n")
    template = yaml.safe_load((ROOT / "benchmark_runs/science20-gpt61-high/agent-model-template.yaml").read_text())
    template["agent"].update(step_limit=32, wall_time_limit_seconds=1080)
    template["model"]["model_kwargs"]["reasoning_effort"] = "low"
    for name in TASKS:
        target = OUT / "tasks" / name
        source = SOURCE / name
        if not target.exists():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("solution"))
            spec = target / "task.toml"
            spec.write_text(spec.read_text().replace("artifacts = []", 'artifacts = ["/app/"]', 1))
        for filename in ("instruction.md", "tests/test.sh"):
            assert (source / filename).read_bytes() == (target / filename).read_bytes()
        assert all((target / p.relative_to(source)).read_bytes() == p.read_bytes()
                   for p in (source / "tests").rglob("*") if p.is_file())
        environment = tomllib.loads((target / "task.toml").read_text())["environment"]
        config = template | {"environment": {
            "run_args": ["--rm", f"--cpus={environment['cpus']}", f"--memory={environment['memory_mb']}m",
                         "--network=none"],
            "timeout": 150, "container_timeout": "2h",
        }}
        (OUT / f"{name}.yaml").write_text(yaml.safe_dump(config))


def trial(job: tuple[str, int]) -> dict:
    name, rep = job
    destination = OUT / "trials" / f"{name}-{rep}"
    marker = destination / "checkpoint-evaluation.json"
    if marker.exists():
        return json.loads(marker.read_text())
    result = run(task=OUT / "tasks" / name, store=OUT / "stores" / f"{name}-{rep}",
                 output=destination, config=OUT / f"{name}.yaml", every=3)
    result = dict(result, task=name, repetition=rep)
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    prepare()
    docker = Path.home() / ".docker"
    with tempfile.TemporaryDirectory(prefix="forkevo-tbench-docker-") as temp:
        cfg = json.loads((docker / "config.json").read_text())
        cfg.pop("proxies", None)
        (Path(temp) / "config.json").write_text(json.dumps(cfg))
        for name in ("cli-plugins", "contexts"):
            if (docker / name).exists():
                (Path(temp) / name).symlink_to(docker / name)
        os.environ.update(DOCKER_CONFIG=temp, DOCKER_DEFAULT_PLATFORM="linux/amd64")
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(trial, [(name, r) for r in range(3) for name in TASKS]))
    (OUT / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
