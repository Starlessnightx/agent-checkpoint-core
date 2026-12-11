#!/usr/bin/env python3
"""Pull selected public GHCR images over IPv4 and load them through an OCI archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.parse import urlencode


REGISTRY = "https://ghcr.io"
ACCEPT = ", ".join(
    [
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)


def curl_bytes(url: str, headers: list[str] | None = None) -> bytes:
    command = ["curl", "-4", "-fsSL", "--retry", "12"]
    for header in headers or []:
        command += ["-H", header]
    command.append(url)
    return subprocess.check_output(command)


def token_for(repository: str) -> str:
    query = urlencode({"scope": f"repository:{repository}:pull", "service": "ghcr.io"})
    payload = json.loads(curl_bytes(f"{REGISTRY}/token?{query}"))
    return payload["token"]


def registry_json(repository: str, reference: str, token: str) -> dict:
    data = curl_bytes(
        f"{REGISTRY}/v2/{repository}/manifests/{reference}",
        [f"Authorization: Bearer {token}", f"Accept: {ACCEPT}"],
    )
    return json.loads(data)


def select_manifest(repository: str, token: str) -> tuple[dict, str]:
    root = registry_json(repository, "latest", token)
    if "manifests" not in root:
        raw = json.dumps(root, separators=(",", ":")).encode()
        return root, "sha256:" + hashlib.sha256(raw).hexdigest()
    choices = [
        item
        for item in root["manifests"]
        if item.get("platform", {}).get("architecture") == "amd64"
        and item.get("platform", {}).get("os") == "linux"
    ]
    if not choices:
        raise RuntimeError("manifest index has no linux/amd64 entry")
    digest = choices[0]["digest"]
    return registry_json(repository, digest, token), digest


def verified(path: Path, digest: str) -> bool:
    if not path.exists():
        return False
    expected = digest.split(":", 1)[1]
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest() == expected


def download_blob(repository: str, digest: str, token: str, cache: Path) -> Path:
    target = cache / digest.split(":", 1)[1]
    if verified(target, digest):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "curl", "-4", "-fL", "--retry", "30",
            "--retry-delay", "3", "--connect-timeout", "20", "-C", "-",
            "-H", f"Authorization: Bearer {token}", "-o", str(target),
            f"{REGISTRY}/v2/{repository}/blobs/{digest}",
        ],
        check=True,
    )
    if not verified(target, digest):
        target.unlink(missing_ok=True)
        raise RuntimeError(f"digest mismatch after download: {digest}")
    return target


def load_image(image: str, work_root: Path, cache: Path) -> None:
    repository = image.removeprefix("ghcr.io/").removesuffix(":latest")
    token = token_for(repository)
    manifest, manifest_digest = select_manifest(repository, token)
    compact_manifest = json.dumps(manifest, separators=(",", ":")).encode()
    actual_digest = "sha256:" + hashlib.sha256(compact_manifest).hexdigest()
    # A registry may canonicalize JSON differently; OCI uses our locally stored bytes.
    manifest_digest = actual_digest
    descriptors = [manifest["config"], *manifest["layers"]]
    with tempfile.TemporaryDirectory(prefix="ghcr-oci-", dir=work_root) as temporary:
        layout = Path(temporary)
        blobs = layout / "blobs" / "sha256"
        blobs.mkdir(parents=True)
        for descriptor in descriptors:
            source = download_blob(repository, descriptor["digest"], token, cache)
            os.link(source, blobs / source.name)
        manifest_name = manifest_digest.split(":", 1)[1]
        (blobs / manifest_name).write_bytes(compact_manifest)
        (layout / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}\n')
        index = {
            "schemaVersion": 2,
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": manifest_digest,
                    "size": len(compact_manifest),
                    "annotations": {"org.opencontainers.image.ref.name": image},
                }
            ],
        }
        (layout / "index.json").write_text(json.dumps(index, separators=(",", ":")))
        archive = work_root / (repository.rsplit(".", 1)[-1] + ".oci.tar")
        with tarfile.open(archive, "w") as output:
            for item in layout.rglob("*"):
                output.add(item, arcname=item.relative_to(layout), recursive=False)
        try:
            subprocess.run(["docker", "load", "-i", str(archive)], check=True)
        finally:
            archive.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    args = parser.parse_args()
    args.work_root.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.status.exists():
        completed = {line.split("\t", 1)[0] for line in args.status.read_text().splitlines()}
    images = [line.strip() for line in args.images.read_text().splitlines() if line.strip()]
    for position, image in enumerate(images, 1):
        if image in completed:
            continue
        print(f"[{position}/{len(images)}] {image}", flush=True)
        load_image(image, args.work_root, args.cache)
        with args.status.open("a") as stream:
            stream.write(f"{image}\tloaded\n")
        print(f"[{position}/{len(images)}] loaded", flush=True)


if __name__ == "__main__":
    main()
