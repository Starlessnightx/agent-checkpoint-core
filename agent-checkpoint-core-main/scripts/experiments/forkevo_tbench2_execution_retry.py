"""Rerun known invalid attempts without moving a scheduled checkpoint."""
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from forkevo_tbench2_paired import NAME, OUT, PILOT, Repository, revision, revision_manifest, run, source


def recover(name):
    group, index, arm = name.split("-")
    retry = OUT / "trials" / (name + "-retry" + os.getenv("FORK_RETRY_NUMBER", "1"))
    options = {"config": OUT / f"{arm}.yaml"}
    store = OUT / "stores" / retry.name
    if group == "checkpoint":
        store = OUT / "stores" / f"checkpoint-{index}"
        donor = OUT / "trials" / f"checkpoint-{index}-prefix/checkpoint-evaluation.json"
        checkpoint, change, config = source(json.loads(donor.read_text()), store)
        options = dict(checkpoint=checkpoint, tail_policy="discard-in-isolated-clone")
        if arm == "H1":
            options.update(config=config, intervention=change)
        else:
            repo = Repository(store)
            node = repo.get_checkpoint(checkpoint)
            state = repo.load_agent(checkpoint)
            changes = repo.differences(state["revision"], revision(), "revision")
            if changes:
                target = repo.create_revision(revision_manifest(state["config"]))
                options["intervention"] = repo.create_intervention(node["revision_id"], target, changes,
                                                                    "Register unchanged H0 under updated adapter")
    if not retry.exists():
        print(run(task=PILOT / "tasks" / NAME, store=store, output=retry, every=3, **options), flush=True)


def main():
    docker = Path.home() / ".docker"
    with tempfile.TemporaryDirectory(prefix="forkevo-execution-retry-") as temp, ThreadPoolExecutor(max_workers=4) as pool:
        cfg = json.loads((docker / "config.json").read_text())
        cfg.pop("proxies", None)
        (Path(temp) / "config.json").write_text(json.dumps(cfg))
        for name in ("cli-plugins", "contexts"):
            if (docker / name).exists():
                (Path(temp) / name).symlink_to(docker / name)
        os.environ.update(DOCKER_CONFIG=temp, DOCKER_DEFAULT_PLATFORM="linux/amd64")
        list(pool.map(recover, sys.argv[1:]))


if __name__ == "__main__":
    main()
