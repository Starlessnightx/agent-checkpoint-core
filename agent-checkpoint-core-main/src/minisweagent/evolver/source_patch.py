"""Prepare and identify candidate Harness source trees."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


PACKAGE = Path("src/minisweagent")


def package_path(base: Path | None) -> Path:
    return (base / PACKAGE if base else Path(__file__).resolve().parents[1]).resolve()


def configured_launcher() -> list[str]:
    value = os.getenv("MINI_EVOLVER_SOURCE_LAUNCHER", "[]")
    if value == "isolated-docker":
        return [sys.executable, "-I", str(Path(__file__).with_name("isolation.py").resolve())]
    launcher = json.loads(value)
    if not isinstance(launcher, list) or any(not isinstance(arg, str) or not arg for arg in launcher):
        raise ValueError("MINI_EVOLVER_SOURCE_LAUNCHER must be isolated-docker or a JSON argument array")
    return launcher


@dataclass(frozen=True)
class SourcePatch:
    root: Path
    launcher: list[str]
    files: list[str]
    sha256: str
    tree_sha256: str

    def verify_tree(self) -> None:
        if fingerprint(self.root) != self.tree_sha256:
            raise ValueError("Candidate modified its staged source tree")

    @property
    def options(self) -> dict:
        return {"worker_source": self.root / "src", "worker_launcher": self.launcher, "worker_source_sha256": self.sha256}

    def revision(self) -> dict:
        code = "import json; from minisweagent.mini_checkpoint.agent_adapter import revision; print(json.dumps(revision()))"
        output = subprocess.check_output(
            [*self.launcher, sys.executable, "-c", code],
            cwd=self.root,
            env=os.environ | {"PYTHONPATH": str(self.root / "src"), "MINI_HARNESS_SOURCE_SHA256": self.sha256},
            text=True,
            timeout=90,
        )
        return json.loads(output.splitlines()[-1])


def fingerprint(root: Path | None) -> str:
    package = package_path(root)
    digest = hashlib.sha256()
    for file in sorted(package.rglob("*")):
        if "__pycache__" in file.parts or file.suffix == ".pyc":
            continue
        if file.is_symlink():
            raise ValueError("Candidate source cannot contain symlinks")
        if file.is_file():
            digest.update((PACKAGE / file.relative_to(package)).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def stage(diff: str, destination: Path, launcher: list[str], base: Path | None = None) -> SourcePatch:
    if not diff.startswith("diff --git ") or len(diff.encode()) > 512_000:
        raise ValueError("Expected a Git unified diff of at most 512 KB")
    if any(line.startswith(("GIT binary patch", "rename from ", "rename to ", "copy from ", "copy to "))
           or line in {"new file mode 120000", "new file mode 160000", "new mode 120000", "new mode 160000"}
           for line in diff.splitlines()):
        raise ValueError("Use text diffs with regular files")
    destination = destination.resolve()
    destination.mkdir(parents=True)
    git_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git_env["GIT_CEILING_DIRECTORIES"] = str(destination.parent)
    patch = destination / "candidate.diff"
    patch.write_text(diff.rstrip("\n") + "\n")
    checked = subprocess.check_output(
        ["git", "apply", "--numstat", "-z", str(patch)], cwd=destination, env=git_env, timeout=30,
    ).decode()
    paths = [Path(row.split("\t", 2)[2]) for row in checked.rstrip("\x00").split("\x00") if row]
    if not paths or any(path.is_absolute() or ".." in path.parts or PACKAGE not in path.parents for path in paths):
        raise ValueError("Patch paths must be inside src/minisweagent")
    shutil.copytree(package_path(base), destination / PACKAGE, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    original = fingerprint(destination)
    subprocess.run(["git", "apply", "--check", str(patch)], cwd=destination, env=git_env, check=True, timeout=30)
    subprocess.run(["git", "apply", str(patch)], cwd=destination, env=git_env, check=True, timeout=30)
    final = fingerprint(destination)
    if original == final:
        raise ValueError("Source patch made no content changes")
    return SourcePatch(destination, launcher, sorted({path.as_posix() for path in paths}),
                       hashlib.sha256(patch.read_bytes()).hexdigest(), final)


def source_context(base: Path | None = None) -> dict:
    package = package_path(base)
    preferred = ("agents/default.py", "environments/docker.py", "models/litellm_model.py",
                 "mini_checkpoint/harbor_worker.py", "mini_checkpoint/agent_adapter.py")
    return {
        "files": sorted(f"{PACKAGE}/{file.relative_to(package)}" for file in package.rglob("*") if file.suffix in {".py", ".yaml", ".yml"}),
        "excerpts": {f"{PACKAGE}/{name}": (package / name).read_text()[:8500] for name in preferred if (package / name).is_file()},
    }

def read_sources(files: list[str], base: Path | None = None) -> dict[str, str]:
    if not isinstance(files, list) or not 1 <= len(files) <= 6:
        raise ValueError("Request between one and six Harness source files")
    package = package_path(base)
    contents = {}
    for item in files:
        path = Path(item)
        if path.is_absolute() or ".." in path.parts or PACKAGE not in path.parents:
            raise ValueError("Only Harness source files can be requested")
        file = (package / path.relative_to(PACKAGE)).resolve()
        if not file.is_relative_to(package) or file.suffix not in {".py", ".yaml", ".yml"}:
            raise ValueError("Unsupported Harness source file")
        contents[path.as_posix()] = file.read_text()[:20_000]
    return contents


def archive_source(store: Path, base: Path | None = None) -> tuple[Path, str]:
    """Keep one immutable source snapshot for all versions using identical code."""
    from tempfile import TemporaryDirectory

    archive = store.resolve() / "harness-sources"
    archive.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".capture-", dir=archive) as temporary:
        tree = Path(temporary) / "tree"
        shutil.copytree(package_path(base), tree / PACKAGE,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        identity = fingerprint(tree)
        destination = archive / identity
        try:
            tree.rename(destination)
        except OSError:
            if not destination.is_dir() or fingerprint(destination) != identity:
                raise
    return destination, identity
