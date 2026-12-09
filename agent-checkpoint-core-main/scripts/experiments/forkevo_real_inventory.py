"""Join Harbor records with checkpoint timings and provenance."""
import hashlib
import json

from forkevo_real_baselines import OUT
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import atomic_json, digest


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    repo = Repository(OUT/"store")
    rows = []
    cohort = read(OUT/"cohort.json")
    tasks = {entry["digest"]: name for name, entry in cohort.items()}
    phases = ("baseline", "full", "fork", "revision", "preflight")
    folders = [p for phase in phases for p in sorted((OUT/phase).glob("*")) if p.is_dir()]
    base_hashes = {}
    for path in (repo.root/"bases").glob("*/manifest.json"):
        base = read(path)
        contract = base["contract"]
        base_hashes[contract["image_id"]] = dict(
            filesystem_sha256=digest(base["filesystem"]),
            runtime_contract_sha256=digest({k:v for k,v in contract.items() if k!="image_id"}))
    for folder in folders:
        score = read(folder/"checkpoint-evaluation.json")
        request = read(folder/"agent/checkpoint-work/request.json")
        task_digest = request.get("task_digest") or score.get("score", {}).get("task_digest")
        task = tasks.get(task_digest)
        scored_digest = score.get("score", {}).get("task_digest")
        identity_ok = bool(task) and scored_digest in (None,task_digest)
        worker = read(folder/"agent/checkpoint-result.json") or read(
            folder/"agent/checkpoint-work/checkpoint-result.json")
        run_id = worker.get("run_id")
        run = repo.get_run(run_id) if run_id else {}
        metrics = run.get("metrics", {})
        lifecycle = repo.root/"runs"/run_id/"lifecycle.jsonl" if run_id else None
        events = []
        if lifecycle and lifecycle.is_file():
            raw = lifecycle.read_bytes()
            events = [json.loads(line) for line in raw.splitlines(keepends=True)
                      if line.endswith(b"\n")]
        trace = folder/"agent/trajectory.json"
        if not trace.is_file() and worker.get("trajectory"):
            from pathlib import Path
            trace = Path(worker["trajectory"])
        trace_sha = None
        if trace.is_file() and score:
            with trace.open("rb") as stream:
                trace_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        tool_observations = {}
        if run_id:
            audit = repo.root/"runs"/run_id/"events.jsonl"
            if audit.is_file():
                with audit.open("rb") as stream:
                    for line in stream:
                        if not line.endswith(b"\n"):
                            break
                        message = json.loads(line).get("message", {})
                        if message.get("role") != "tool":
                            continue
                        rc = message.get("extra", {}).get("returncode")
                        guidance = "run a targeted diagnostic" in str(message.get("content"))
                        key = f"returncode={rc}, guidance={guidance}"
                        tool_observations[key] = tool_observations.get(key,0) + 1
        image = read(folder/"agent/retained-base.json").get("image_id")
        if run.get("source_checkpoint_id"):
            image = repo.base(repo.get_checkpoint(run["source_checkpoint_id"])["base_id"])["contract"]["image_id"]
        rows.append(dict(task=task, task_digest=task_digest, identity_ok=identity_ok,
                         execution_image=image, base_fingerprints=base_hashes.get(image),
                         trajectory_sha256=trace_sha, tool_observations=tool_observations,phase=folder.parent.name, trial=folder.name, evaluation=score,
                         finalized=bool(score), run_id=run_id, worker=worker, source=run.get("source_checkpoint_id"),
                         revision=run.get("revision_id"), metrics=metrics,
                         restore_seconds=next((e["seconds"] for e in events
                                              if e["kind"]=="restore_complete"), None),
                         checkpoint_deferrals=sum(e["kind"]=="checkpoint_deferred" for e in events)))
    atomic_json(OUT/"trial-inventory.json",rows)
    print(f"Recorded provenance for {len(rows)} Harbor trials")


if __name__ == "__main__":
    main()
