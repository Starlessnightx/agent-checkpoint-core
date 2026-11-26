"""Retry the official verifier on an immutable endpoint after missing test evidence."""
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from forkevo_tbench2_paired import NAME, OUT, PILOT, run


def retry(marker: Path) -> None:
    report = json.loads(marker.read_text())
    checkpoint = report.get("checkpoint_id")
    if not checkpoint:
        return
    log = marker.parent / "verifier/test-stdout.txt"
    content = log.read_text(errors="replace") if log.exists() else ""
    if re.search(r"Summary: \d+ passed, \d+ failed out of 63 tests", content):
        return
    if not any(message in content for message in ("failed to download", "Failed to download", "uvx: command not found",
                                                   "error: Failed", "Could not resolve")):
        return
    _, _, arm, *_ = marker.parent.name.split("-")
    if arm == "prefix":
        return
    request = json.loads((marker.parent / "agent/checkpoint-work/request.json").read_text())
    store = Path(request["store"])
    for n in range(1, 4):
        output = OUT / "trials" / f"{marker.parent.name}-reverify{n}"
        saved = output / "checkpoint-evaluation.json"
        if not saved.exists() and not output.exists():
            run(task=PILOT / "tasks" / NAME, store=store, output=output,
                checkpoint=checkpoint, verify_only=True)
        verified_log = output / "verifier/test-stdout.txt"
        if saved.exists() and verified_log.exists() and re.search(
                r"Summary: \d+ passed, \d+ failed out of 63 tests", verified_log.read_text(errors="replace")):
            print(f"Verifier retry {n} recovered {marker.parent.name}", flush=True)
            return
    print(f"Verifier retry exhausted for {marker.parent.name}", flush=True)


def main():
    docker = Path.home() / ".docker"
    with tempfile.TemporaryDirectory(prefix="forkevo-reverify-docker-") as temp, ThreadPoolExecutor(max_workers=2) as pool:
        cfg = json.loads((docker / "config.json").read_text())
        cfg.pop("proxies", None)
        (Path(temp) / "config.json").write_text(json.dumps(cfg))
        for name in ("cli-plugins", "contexts"):
            if (docker / name).exists():
                (Path(temp) / name).symlink_to(docker / name)
        os.environ.update(DOCKER_CONFIG=temp, DOCKER_DEFAULT_PLATFORM="linux/amd64")
        scheduled = set()
        while True:
            for marker in sorted((OUT / "trials").glob("*/checkpoint-evaluation.json")):
                if "reverify" not in marker.parent.name and marker not in scheduled:
                    scheduled.add(marker)
                    pool.submit(retry, marker)
            if (OUT / "pairs.json").exists():
                break
            time.sleep(15)


if __name__ == "__main__":
    main()
