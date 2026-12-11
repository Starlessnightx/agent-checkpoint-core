import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


PROTECTED_CHECKPOINT_PATHS = ("src/minisweagent/mini_checkpoint", "src/minisweagent/checkpoint.py")


def directory_digest(root: Path, relative_paths: tuple[str, ...] = PROTECTED_CHECKPOINT_PATHS) -> str:
    digest = hashlib.sha256()
    for relative in relative_paths:
        path = root / relative
        files = sorted([path] if path.is_file() else path.rglob("*"))
        for file in files:
            if file.is_file() and "__pycache__" not in file.parts:
                digest.update(file.relative_to(root).as_posix().encode())
                digest.update(file.read_bytes())
    return digest.hexdigest()


class TaskArtifactTree:
    def __init__(self, root: Path, task_id: str, framework_source: Path):
        self.root = root / "tasks" / task_id
        self.task_id = task_id
        self.framework_source = framework_source
        self.tree_path = self.root / "version-tree.json"

    def initialize(self, task: dict[str, Any]) -> None:
        for path in (
            self.root / "baseline",
            self.root / "analysis" / "baseline",
            self.root / "checkpoints",
            self.root / "repairs",
        ):
            path.mkdir(parents=True, exist_ok=True)
        (self.root / "task.json").write_text(json.dumps(task, ensure_ascii=False, indent=2))
        if not self.tree_path.exists():
            self._save({
                "schema_version": 1,
                "task_id": self.task_id,
                "checkpoint_framework_digest": directory_digest(self.framework_source),
                "versions": {
                    "baseline": {"parent": None, "kind": "original_agent", "path": "baseline", "status": "created"}
                },
            })

    def create_repair(self, version_id: str, parent: str, strategy: dict[str, Any]) -> Path:
        tree = self._load()
        if version_id in tree["versions"]:
            raise ValueError(f"Version already exists: {version_id}")
        if parent not in tree["versions"]:
            raise ValueError(f"Unknown parent version: {parent}")
        target = self.root / "repairs" / version_id
        target.mkdir(parents=True, exist_ok=False)
        source = self.framework_source if parent == "baseline" else self.root / "repairs" / parent / "agent-framework"
        shutil.copytree(source, target / "agent-framework", ignore=shutil.ignore_patterns(".git", ".pytest_cache", "__pycache__"))
        for relative in ("run", "analysis"):
            (target / relative).mkdir()
        (target / "strategy.json").write_text(json.dumps(strategy, ensure_ascii=False, indent=2))
        tree["versions"][version_id] = {
            "parent": parent,
            "kind": "repaired_agent",
            "path": f"repairs/{version_id}",
            "status": "strategy_created",
        }
        self._save(tree)
        return target

    def verify_checkpoint_framework(self, version_id: str) -> bool:
        tree = self._load()
        candidate = self.root / tree["versions"][version_id]["path"] / "agent-framework"
        actual = directory_digest(candidate)
        expected = tree["checkpoint_framework_digest"]
        if actual != expected:
            raise ValueError("Candidate modified the protected checkpoint framework")
        return True

    def record_result(self, version_id: str, reward: dict[str, Any], status: str = "evaluated") -> None:
        self.verify_checkpoint_framework(version_id)
        tree = self._load()
        version = tree["versions"][version_id]
        target = self.root / version["path"]
        (target / "reward.json").write_text(json.dumps(reward, ensure_ascii=False, indent=2))
        version["status"] = status
        version["reward"] = reward.get("reward")
        self._save(tree)
        (self.root / "version-tree.txt").write_text(self.render())

    def render(self) -> str:
        versions = self._load()["versions"]
        children: dict[str, list[str]] = {}
        for key, value in versions.items():
            if value["parent"] is not None:
                children.setdefault(value["parent"], []).append(key)
        lines = [self.task_id, "└── baseline"]

        def visit(parent: str, prefix: str) -> None:
            values = sorted(children.get(parent, []))
            for index, key in enumerate(values):
                last = index == len(values) - 1
                item = versions[key]
                reward = "" if item.get("reward") is None else f" reward={item['reward']}"
                lines.append(f"{prefix}{'└──' if last else '├──'} {key} [{item['status']}]{reward}")
                visit(key, prefix + ("    " if last else "│   "))

        visit("baseline", "    ")
        return "\n".join(lines) + "\n"

    def _load(self) -> dict[str, Any]:
        return json.loads(self.tree_path.read_text())

    def _save(self, value: dict[str, Any]) -> None:
        temporary = self.tree_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        temporary.replace(self.tree_path)
