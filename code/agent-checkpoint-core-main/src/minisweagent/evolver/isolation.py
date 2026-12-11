"""Launch source probes and workers on a dedicated Docker execution host."""

import json
import os
import re
import signal
import stat
import subprocess
import sys
import uuid
from pathlib import Path


def verify_worker_output(work: Path, store: Path) -> None:
    def regular(path: Path, *, directory: bool = False) -> None:
        mode = path.lstat().st_mode
        if not stat.S_ISREG(mode) and not (directory and stat.S_ISDIR(mode)):
            raise ValueError("Candidate produced a special file or symlink")

    result = work / "checkpoint-result.json"
    if result.exists() or result.is_symlink():
        regular(result)
        if result.stat().st_size > 1024**2:
            raise ValueError("Worker result metadata exceeds 1 MiB")
        record = json.loads(result.read_text())
        run_id = record.get("run_id")
        if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{30,64}", run_id):
            raise ValueError("Worker result run ID is invalid")
        if trajectory := record.get("trajectory"):
            expected = store / "runs" / run_id / "trajectory.json"
            if Path(trajectory) != expected or expected.resolve() != expected:
                raise ValueError("Worker trajectory escapes its run directory")
            regular(expected)
    artifacts = work / "artifacts"
    if artifacts.exists() or artifacts.is_symlink():
        regular(artifacts, directory=True)
        for path in artifacts.rglob("*"):
            regular(path, directory=True)


def transfer_image(docker: list[str], image_id: str) -> None:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("Expected a pinned Harbor image ID")
    probe = subprocess.run([*docker, "image", "inspect", image_id], capture_output=True, timeout=30)
    if probe.returncode == 0:
        return
    tag = "mini-checkpoint-base:" + image_id.removeprefix("sha256:")
    actual = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", tag],
                                     text=True, timeout=30).strip()
    if actual != image_id:
        raise ValueError("Retained Harbor image tag does not match the pinned ID")
    with subprocess.Popen(["docker", "image", "save", tag], stdout=subprocess.PIPE) as export:
        try:
            subprocess.run([*docker, "image", "load"], stdin=export.stdout, check=True, timeout=900)
            if export.wait(timeout=30):
                raise RuntimeError("Could not export pinned Harbor image")
        finally:
            if export.poll() is None:
                export.kill()
    subprocess.run([*docker, "image", "inspect", image_id], stdout=subprocess.DEVNULL, check=True, timeout=30)


def launch(args: list[str]) -> int:
    context = os.environ["MINI_EVOLVER_ISOLATED_DOCKER_CONTEXT"]
    image = os.environ["MINI_EVOLVER_ISOLATED_WORKER_IMAGE"]
    shared = Path(os.environ["MINI_EVOLVER_ISOLATED_SHARED_ROOT"]).resolve()
    if context in {"default", "desktop-linux", os.getenv("DOCKER_CONTEXT", "default")}:
        raise ValueError("Select a separately provisioned candidate Docker context")
    info = json.loads(subprocess.check_output(["docker", "context", "inspect", context], text=True))
    host = info[0]["Endpoints"]["docker"]["Host"]
    if not host.startswith("ssh://"):
        raise ValueError("The candidate context must address a dedicated SSH Docker host")
    source = Path(os.environ["PYTHONPATH"]).resolve()
    if not source.is_relative_to(shared):
        raise ValueError("Candidate source is outside the dedicated shared root")
    command = args[1:]
    probe = len(command) == 2 and command[0] == "-c"
    worker = command[:2] == ["-m", "minisweagent.mini_checkpoint.harbor_worker"]
    if not probe and not worker:
        raise ValueError("Only source probes and checkpoint workers are supported")

    def bind(path: Path, readonly: bool) -> str:
        path = path.resolve()
        if not path.is_relative_to(shared) or "," in str(path):
            raise ValueError("Worker paths must be scoped to the isolated shared root")
        return f"type=bind,src={path},dst={path}" + (",readonly" if readonly else "")

    name = "mini-evolver-" + uuid.uuid4().hex[:16]
    docker = ["docker", "--context", context]
    options = ["--rm", "--name", name, "--cpus", "2", "--memory", "4g", "--pids-limit", "256",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only",
               "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m", "--workdir", str(source.parent),
               "--mount", bind(source, True), "-e", f"PYTHONPATH={source}",
               "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "MSWEA_GLOBAL_CONFIG_DIR=/tmp/mini-config",
               "-e", "MSWEA_SILENT_STARTUP=1", "-e", "MINI_HARNESS_SOURCE_SHA256"]
    if probe:
        options += ["--network", "none"]
    else:
        work = Path(command[command.index("--output") + 1]).resolve()
        request_path = Path(command[command.index("--request") + 1]).resolve()
        if not request_path.is_relative_to(work):
            raise ValueError("Request must be inside the worker output directory")
        request = json.loads(request_path.read_text())
        store = Path(request["store"])
        if work == shared or store.resolve() == shared or work.is_relative_to(store.resolve()):
            raise ValueError("Use independent scoped worker output and checkpoint store directories")
        options += ["--mount", bind(work, False), "--mount", bind(store, False)]
        if request.get("config"):
            options += ["--mount", bind(Path(request["config"]), True)]
        # The socket belongs to the disposable VM, never the trusted Harbor host.
        socket = os.getenv("MINI_EVOLVER_ISOLATED_DOCKER_SOCKET", "/var/run/docker.sock")
        if not Path(socket).is_absolute() or "," in socket:
            raise ValueError("Expected an absolute candidate Docker socket path")
        options += ["--mount", f"type=bind,src={socket},dst=/var/run/docker.sock"]
        allowed = os.getenv("MINI_EVOLVER_ISOLATED_EXECUTOR_ENV", "").split()
        if set(allowed) & {"MINI_EVOLVER_API_KEY", "GH_TOKEN", "GITHUB_TOKEN", "SSH_AUTH_SOCK"}:
            raise ValueError("Evolver and host credentials may not enter a candidate worker")
        for key in allowed:
            options += ["-e", key]
        transfer_image(docker, request["harbor_image"])
    try:
        code = subprocess.run([*docker, "run", *options, image, "python", *command],
                              timeout=None if worker else 60, check=False).returncode
    finally:
        try:
            subprocess.run([*docker, "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=30, check=False)
        finally:
            if worker:
                try:
                    verify_worker_output(work, store.resolve())
                except (ValueError, OSError):
                    result = work / "checkpoint-result.json"
                    if result.is_symlink() or result.is_file():
                        result.unlink()
                    raise
    return code

if __name__ == "__main__":
    def terminate(*_):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(launch(sys.argv[1:]))
