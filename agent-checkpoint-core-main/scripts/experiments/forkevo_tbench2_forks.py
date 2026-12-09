"""Schedule the predeclared forks once each independent source is committed."""
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from forkevo_tbench2_paired import N, OUT, Repository, revision, revision_manifest, run_one, source


def pair(index, report):
    store = OUT / "stores" / f"checkpoint-{index}"
    checkpoint, change, config = source(report, store)
    repo = Repository(store)
    node = repo.get_checkpoint(checkpoint)
    state = repo.load_agent(checkpoint)
    revision_changes = repo.differences(state["revision"], revision(), "revision")
    control = None
    if revision_changes:
        target = repo.create_revision(revision_manifest(state["config"]))
        control = repo.create_intervention(node["revision_id"], target, revision_changes,
                                           "Register the observation-template field without editing H0")
    with ThreadPoolExecutor(max_workers=2) as pool:
        arms = [
            pool.submit(run_one, "checkpoint", index, "H0", checkpoint=checkpoint, intervention=control),
            pool.submit(run_one, "checkpoint", index, "H1", checkpoint=checkpoint, intervention=change, config=config),
        ]
        for arm in arms:
            arm.result()


def main():
    docker = Path.home() / ".docker"
    with tempfile.TemporaryDirectory(prefix="forkevo-resume-docker-") as temp, ThreadPoolExecutor(max_workers=4) as pool:
        cfg = json.loads((docker / "config.json").read_text())
        cfg.pop("proxies", None)
        (Path(temp) / "config.json").write_text(json.dumps(cfg))
        for name in ("cli-plugins", "contexts"):
            if (docker / name).exists():
                (Path(temp) / name).symlink_to(docker / name)
        os.environ.update(DOCKER_CONFIG=temp, DOCKER_DEFAULT_PLATFORM="linux/amd64")
        pending = {}
        while len(pending) < N:
            for index in range(N):
                marker = OUT / "trials" / f"checkpoint-{index}-prefix" / "checkpoint-evaluation.json"
                if index not in pending and marker.exists():
                    pending[index] = pool.submit(pair, index, json.loads(marker.read_text()))
            if len(pending) < N:
                time.sleep(10)
        for job in pending.values():
            job.result()


if __name__ == "__main__":
    main()
