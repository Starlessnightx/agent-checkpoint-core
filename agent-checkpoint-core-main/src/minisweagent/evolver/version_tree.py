"""Read the Harness search tree from persisted version records."""

from pathlib import Path

from minisweagent.evolver.analysis import read


def version_tree(root: Path) -> dict:
    versions = {}
    for path in sorted(root.rglob("harness-version.json")):
        record = read(path)
        if record.get("schema_version") != 1:
            raise ValueError(f"Unsupported Harness version record at {path}")
        key = (record["parent_id"], record["version_id"], record["patch_id"])
        entry = versions.setdefault(key, {**record, "attempts": []})
        entry["attempts"].append(dict(record=str(path), status=record["status"],
                                      local_evaluation_ids=record.get("local_evaluation_ids", []),
                                      global_evaluation_ids=record.get("global_evaluation_ids", [])))
        if record["status"] == "Accepted":
            entry["status"] = "Accepted"
    roots = sorted({node["parent_id"] for node in versions.values()} - {node["version_id"] for node in versions.values()})
    return {"schema_version": 1, "roots": roots, "versions": list(versions.values())}
