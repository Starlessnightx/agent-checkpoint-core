#!/usr/bin/env python3
"""Black-box acceptance test for checkpoint, restore, fork, and registry semantics."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def run(*args, check=True):
    p = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and p.returncode:
        raise RuntimeError(f"failed: {' '.join(args)}\n{p.stdout}\n{p.stderr}")
    return p.stdout.strip()


def docker(*args):
    return run("docker", *args)


def inspect_layers(image):
    return json.loads(docker("image", "inspect", image))[0]["RootFS"]["Layers"]


def container_read(container, command):
    return docker("exec", container, "sh", "-lc", command)


def assert_eq(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--manager", default="./checkpoint_agent.py")
    a = p.parse_args()
    suffix = str(int(time.time()))
    source = f"validation-{suffix}"
    branch = f"validation-{suffix}-fork"
    restored = f"agent-cp-{source}-restored-proof"

    def manager(*args):
        return json.loads(run(a.manager, *args))

    manager("init", "--task", source, "--image", a.image)
    manager("exec", "--task", source, "--thought", "create state and dependency",
            "--command", "printf state-v1 > /app/state.txt; printf '#!/bin/sh\\necho dependency-ok\\n' > /usr/local/bin/checkpoint-dep; chmod +x /usr/local/bin/checkpoint-dep")
    manager("exec", "--task", source, "--thought", "advance source timeline",
            "--command", "printf state-v2 > /app/state.txt; printf source-only > /app/source-only.txt",
            "--db-dump-cmd", "printf database-at-step2")
    manager("fork", "--task", source, "--step", "1", "--new-task", branch)
    manager("exec", "--task", branch, "--thought", "advance fork independently",
            "--command", "printf branch-v2 > /app/state.txt; printf branch-only > /app/branch-only.txt")
    manager("restore", "--task", source, "--step", "1", "--name", restored)

    root = Path.home() / ".agent-checkpoint"
    source_meta = json.loads((root / "tasks" / source / "task.json").read_text())
    branch_meta = json.loads((root / "tasks" / branch / "task.json").read_text())
    registry = json.loads((root / "registry.json").read_text())
    source_container = source_meta["container"]
    branch_container = branch_meta["container"]

    # Exact filesystem and dependency state at each head and restored point.
    assert_eq(container_read(source_container, "cat /app/state.txt"), "state-v2", "source state")
    assert_eq(container_read(branch_container, "cat /app/state.txt"), "branch-v2", "branch state")
    assert_eq(container_read(restored, "cat /app/state.txt"), "state-v1", "restored state")
    assert_eq(container_read(source_container, "checkpoint-dep"), "dependency-ok", "source dependency")
    assert_eq(container_read(branch_container, "checkpoint-dep"), "dependency-ok", "branch dependency")
    assert_eq(container_read(restored, "checkpoint-dep"), "dependency-ok", "restored dependency")
    assert_eq(container_read(source_container, "test -e /app/branch-only.txt; echo $?"), "1", "source isolation")
    assert_eq(container_read(branch_container, "test -e /app/source-only.txt; echo $?"), "1", "branch isolation")
    assert_eq(container_read(restored, "test -e /app/source-only.txt; echo $?"), "1", "restore isolation")
    assert_eq(container_read(source_container, "cat /opt/checkpoint-agent/db/step-0002.dump"),
              "database-at-step2", "database dump")
    assert_eq(container_read(restored, "test -e /opt/checkpoint-agent/db/step-0002.dump; echo $?"),
              "1", "database rollback")

    # A true image chain must have exact layer-prefix relationships.
    source0 = f"agent-checkpoint/{source}:step-0000"
    source1 = f"agent-checkpoint/{source}:step-0001"
    source2 = f"agent-checkpoint/{source}:step-0002"
    branch2 = f"agent-checkpoint/{branch}:step-0002"
    l0, l1, l2, lb = map(inspect_layers, (source0, source1, source2, branch2))
    if not (l1[:-1] == l0 and l2[:-1] == l1 and lb[:-1] == l1):
        raise AssertionError("physical Docker layer ancestry is not incremental")
    if l2[-1] == lb[-1]:
        raise AssertionError("source and fork did not diverge")

    # Registry topology and immutable source head.
    assert_eq(source_meta["latest_step"], 2, "source head")
    assert_eq(branch_meta["latest_step"], 2, "branch head")
    assert_eq(branch_meta["forked_from"]["task"], source, "fork source")
    assert_eq(branch_meta["forked_from"]["step"], 1, "fork step")
    assert_eq(registry["checkpoints"][f"{branch}:0002"]["parent_node"],
              f"{source}:0001", "registry fork edge")
    assert_eq(registry["branches"][source]["head_step"], 2, "registry source head")
    assert_eq(registry["branches"][branch]["head_step"], 2, "registry branch head")

    source_traj = container_read(source_container, "cat /opt/checkpoint-agent/state/trajectory.jsonl")
    branch_traj = container_read(branch_container, "cat /opt/checkpoint-agent/state/trajectory.jsonl")
    assert "advance source timeline" in source_traj and "advance fork independently" not in source_traj
    assert "advance fork independently" in branch_traj and "advance source timeline" not in branch_traj

    result = {
        "passed": True,
        "source_task": source,
        "branch_task": branch,
        "restored_container": restored,
        "checks": [
            "filesystem rollback", "dependency persistence", "database dump rollback",
            "branch isolation", "trajectory isolation", "physical layer ancestry",
            "registry fork edge", "source immutability",
        ],
        "layers": {"step0": len(l0), "step1": len(l1), "source_step2": len(l2),
                   "branch_step2": len(lb)},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
