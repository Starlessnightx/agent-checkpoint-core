"""Export local, inspectable evidence from one recorded evaluation round."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from minisweagent.evolver.analysis import read
from minisweagent.evolver.schemas import PairedResult


def export_round(round_dir: Path, output: Path) -> dict:
    files = {}
    for name in ("case.json", "handoff.json", "edit-manifest.json", "patch-spec.json", "harness-version.json",
                 "paired-result.json", "effect-profile.json", "revision-record.json", "round-result.json",
                 "full-evaluation.json", "evolution.json", "role-interactions.json", "revision-request.json"):
        path = round_dir / name
        if path.is_file():
            files[name] = path
    if "round-result.json" not in files:
        raise ValueError("Expected a completed round directory")
    if pair_path := files.get("paired-result.json"):
        pair = PairedResult.model_validate(read(pair_path))
        for side, branch in (("h0", pair.baseline), ("h1", pair.candidate)):
            if branch.trajectory and Path(branch.trajectory).is_file():
                files[f"trajectories/{side}.json"] = Path(branch.trajectory)
    manifest = {"schema_version": 1, "files": {}}
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, path in files.items():
            blob = path.read_bytes()
            archive.writestr(name, blob)
            manifest["files"][name] = hashlib.sha256(blob).hexdigest()
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    return manifest
