#!/usr/bin/env python3
"""Pull the selected GHCR images through a reachable mirror and retain original tags."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--mirror", default="ghcr.nju.edu.cn")
    args = parser.parse_args()
    images = [line.strip() for line in args.images.read_text().splitlines() if line.strip()]
    completed = set()
    if args.status.exists():
        completed = {line.split("\t", 1)[0] for line in args.status.read_text().splitlines()}
    for position, original in enumerate(images, 1):
        original = original if ":" in original.rsplit("/", 1)[-1] else original + ":latest"
        if original in completed:
            continue
        mirror = original.replace("ghcr.io", args.mirror, 1)
        print(f"[{position}/{len(images)}] pulling {original}", flush=True)
        subprocess.run(["docker", "pull", mirror], check=True)
        subprocess.run(["docker", "tag", mirror, original], check=True)
        image_id = subprocess.check_output(
            ["docker", "image", "inspect", original, "--format", "{{.Id}}"], text=True
        ).strip()
        with args.status.open("a") as stream:
            stream.write(f"{original}\t{image_id}\n")
        print(f"[{position}/{len(images)}] ready {image_id}", flush=True)


if __name__ == "__main__":
    main()
