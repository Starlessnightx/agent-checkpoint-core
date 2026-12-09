"""Score saved terminal states using a cached copy of the official test dependencies."""
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from forkevo_tbench2_null import OUT, depth
from minisweagent.mini_checkpoint.harbor_worker import materialize


def recover(job):
    root, task, group, index, arm = job
    name = f"{group}-{index}-{arm}"
    if (root/"outcomes"/(name+".json")).exists():
        return
    for attempt in (0, 1):
        trial = root/"trials"/f"{name}-{attempt}"
        marker = trial/"checkpoint-evaluation.json"
        if not marker.exists():
            continue
        metadata = json.loads(marker.read_text())
        checkpoint = metadata.get("checkpoint_id")
        if not checkpoint:
            continue
        request = json.loads((trial/"agent/checkpoint-work/request.json").read_text())
        store = depth.Repository(Path(request["store"]))
        if store.get_checkpoint(checkpoint)["resume_phase"] != "terminal":
            continue
        path = root/"cached-verifier"/trial.name
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="forkevo-null-verify-") as temp:
            materialize(store, checkpoint, Path(temp), ["/app/"])
            tests = depth.PILOT/"tasks"/task/"tests"
            output = subprocess.run(
                ["docker", "run", "--rm", "--pull=never", "--platform=linux/amd64", "--network=none",
                 "--cpus=1", "--memory=2048m", "-w", "/app", "--mount",
                 f"type=bind,src={Path(temp)/'artifacts/app'},dst=/app",
                 "--mount", f"type=bind,src={tests},dst=/tests,readonly",
                 "--mount", f"type=bind,src={path},dst=/logs",
                 "forkevo-null-verifier:py313", "python", "-m", "pytest",
                 "--ctrf", "/logs/ctrf.json", "/tests/test_outputs.py", "-rA"],
                capture_output=True, text=True, timeout=2400,
            )
        (path/"test-stdout.txt").write_text(output.stdout+"\n"+output.stderr)
        if output.returncode not in (0, 1) or not (path/"ctrf.json").exists():
            continue
        counts = json.loads((path/"ctrf.json").read_text())["results"]["summary"]
        if task.startswith("schemelike"):
            matches = re.findall(r"Summary: (\d+) passed, (\d+) failed out of 63 tests", output.stdout)
            if not matches:
                # Pytest suppresses successful captured output. A passing official test requires 63/63.
                if output.returncode:
                    continue
                passed = 63
            else:
                passed = int(matches[-1][0])
            assert (passed == 63) == (output.returncode == 0)
        else:
            assert counts["tests"] == 3
            passed = counts["passed"]
            assert (passed == 3) == (output.returncode == 0)
        native = json.loads((trial/"agent/checkpoint-result.json").read_text())
        result = dict(group="late" if group == "early" else group, index=index, arm=arm,
                      attempt=attempt, official=int(output.returncode == 0), subcases=passed,
                      checkpoint=checkpoint, source_checkpoint=request["checkpoint"],
                      output=str(path), verifier_mode="cached-official-tests",
                      trajectory=native["trajectory"], hints=0)
        depth.save(root/"outcomes"/(name+".json"), result)
        print(name, passed, "cached official tests", flush=True)
        return


def main():
    tasks = ((OUT, depth.NAME, "late"),
             (OUT.with_name(OUT.name+"-calendar"), "constraints-scheduling", "early"))
    jobs = [(root, task, method, index, arm) for root, task, group in tasks
            for method in ("full", group) for index in range(3) for arm in depth.ARMS
            if f"{root.name}:{method}-{index}-{arm}" in sys.argv[1:]
            or (len(sys.argv) == 1 and (root/"arms.json").exists())]
    with tempfile.TemporaryDirectory(prefix="forkevo-null-cached-docker-") as temp, concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        original = Path.home()/".docker"
        config = json.loads((original/"config.json").read_text())
        config.pop("proxies", None)
        (Path(temp)/"config.json").write_text(json.dumps(config))
        for name in ("contexts", "cli-plugins"):
            if (original/name).exists():
                (Path(temp)/name).symlink_to(original/name)
        os.environ.update(DOCKER_DEFAULT_PLATFORM="linux/amd64", DOCKER_CONFIG=temp)
        list(pool.map(recover,jobs))


if __name__ == "__main__":
    main()
