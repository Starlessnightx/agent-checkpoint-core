"""Content-addressed Harness sources and an append-only lineage graph."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from minisweagent.evolver.analysis import read, save
from minisweagent.evolver.schemas import DAGEdge, HarnessVersion
from minisweagent.evolver.source_patch import PACKAGE, fingerprint, package_path


def identity(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class HarnessDAG:
    def __init__(self, root: Path):
        self.root = root
        self.path = root / "harness-dag.json"
        data = read(self.path) if self.path.is_file() else {"schema_version": 1, "versions": {}, "edges": []}
        if data["schema_version"] != 1:
            raise ValueError("Unknown Harness DAG schema")
        self.versions = {key: HarnessVersion.model_validate(value) for key, value in data["versions"].items()}
        self.edges = [DAGEdge.model_validate(edge) for edge in data["edges"]]
        self._validate()

    def _validate(self) -> None:
        if any(edge.parent not in self.versions or edge.child not in self.versions for edge in self.edges):
            raise ValueError("Harness DAG contains a dangling edge")
        for key in self.versions:
            if key in self.ancestors(key):
                raise ValueError("Harness DAG contains a cycle")

    def ancestors(self, key: str) -> set[str]:
        found = set()
        stack = [key]
        while stack:
            child = stack.pop()
            for edge in self.edges:
                if edge.child == child and edge.parent not in found:
                    found.add(edge.parent)
                    stack.append(edge.parent)
        return found

    def common_ancestor(self, left: str, right: str) -> str | None:
        intersection = (self.ancestors(left) | {left}) & (self.ancestors(right) | {right})
        return max(intersection, key=lambda key: (len(self.ancestors(key)), key), default=None)

    def children(self, key: str) -> list[str]:
        return sorted({edge.child for edge in self.edges if edge.parent == key})

    def flush(self) -> None:
        save(self.path, self.export())

    def export(self, status: str | None = None, *, retained_only: bool = False) -> dict:
        retained = {key for key, node in self.versions.items() if node.creation_type == "root" or (
            node.status in {"PENDING_FULL", "GLOBALLY_VERIFIED", "ACCEPTED"}
        )}
        nodes = {key: record.model_dump(mode="json") for key, record in self.versions.items()
                 if (not retained_only or key in retained) and (status is None or record.status == status)}
        edges = [edge.model_dump(mode="json") for edge in self.edges if edge.parent in nodes and edge.child in nodes]
        if retained_only:
            parents = {}
            for edge in self.edges:
                parents.setdefault(edge.child, set()).add(edge.parent)
            direct = {(edge["parent"], edge["child"]) for edge in edges}
            for child in nodes:
                visited = set()
                stack = list(parents.get(child, set()) - retained)
                while stack:
                    parent = stack.pop()
                    if parent in visited:
                        continue
                    visited.add(parent)
                    if parent in retained:
                        if parent in nodes and (parent, child) not in direct:
                            edges.append({"parent": parent, "child": child, "kind": "retained_lineage"})
                    else:
                        stack.extend(parents.get(parent, set()))
        return {"schema_version": 1, "versions": nodes, "edges": edges}

    def add(self, source: Path, config: dict, *, parent: str | None = None, kind: str = "root",
            patches: list[str] | None = None, merged: list[str] | None = None, worker: bool = False) -> HarnessVersion:
        if (kind == "root") != (parent is None):
            raise ValueError("Harness parent does not match creation type")
        for key in ([parent] if parent else []) + (merged or []):
            if key not in self.versions:
                raise ValueError("Unknown Harness parent")
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root) as temporary:
            bundle = Path(temporary)
            shutil.copytree(package_path(source), bundle / PACKAGE, symlinks=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            source_hash = fingerprint(bundle)
            config_hash = identity(config)
            key = identity([source_hash, config_hash])
            directory = self.root / "versions" / key
            if key not in self.versions:
                if not directory.exists():
                    directory.parent.mkdir(parents=True, exist_ok=True)
                    save(bundle / "config.json", config)
                    bundle.rename(directory)
                if fingerprint(directory) != source_hash or identity(read(directory / "config.json")) != config_hash:
                    raise ValueError("Harness snapshot identity does not match its contents")
                self.versions[key] = HarnessVersion(
                    version_id=key, source_hash=source_hash, config_hash=config_hash,
                    source_ref=str(directory), config_ref=str(directory / "config.json"),
                    source_parent_id=parent, creation_type=kind, patch_ids=patches or [], merged_from_ids=merged or [],
                    worker=worker, active=kind == "root",
                )
        for origin, edge_kind in [(parent, "source_parent"), (parent, None if kind == "merge" else kind)] + [
            (other, "merge_provenance") for other in merged or []
        ]:
            if origin is None or edge_kind is None or origin == key or key in self.ancestors(origin):
                continue
            edge = DAGEdge(parent=origin, child=key, kind=edge_kind)
            if edge not in self.edges:
                self.edges.append(edge)
        self.flush()
        return self.versions[key]

    def verify(self) -> None:
        for version in self.versions.values():
            if fingerprint(Path(version.source_ref)) != version.source_hash or identity(read(Path(version.config_ref))) != version.config_hash:
                raise ValueError(f"Harness snapshot changed: {version.version_id}")
