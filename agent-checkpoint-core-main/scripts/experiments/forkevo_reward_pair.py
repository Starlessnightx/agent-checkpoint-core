"""Run paired branches at the first affected request, using independent prefixes."""
import json
from pathlib import Path

import yaml

from forkevo_real_analysis import outcome
from forkevo_real_baselines import OUT as PREVIOUS
from forkevo_reward_prefix import OUT
from minisweagent.mini_checkpoint.agent_adapter import revision
from minisweagent.mini_checkpoint.harbor_runner import run
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import atomic_json
from minisweagent.mini_checkpoint.tree_cli import configured, make_model, revision_manifest


def paired_source(repo, evaluation):
    folder = Path(evaluation["output"]) / "agent"
    meta = json.loads((folder/"checkpoint-result.json").read_text())
    work = repo.root/"runs"/meta["run_id"]
    messages = json.loads(Path(meta["trajectory"]).read_text())["messages"]
    trigger = next((i for i, m in enumerate(messages) if m["role"] == "tool"
                    and (m.get("extra", {}).get("returncode") not in (None, 0)
                         or m.get("extra", {}).get("exception_info"))), None)
    requests = [json.loads(line) for line in (work/"lifecycle.jsonl").read_text().splitlines()]
    first = next((r for r in requests if r["kind"] == "agent_model_request"
                  and trigger is not None and r["message_cursor"] > trigger), None)
    if first is None:
        return "not_triggered", None
    node = next((r for r in repo.ancestors(meta["checkpoint_id"], 10000)
                 if r["resume_phase"] == "next_query" and r["audit_cursor"] == first["message_cursor"]
                 and r["model_call_count"] == first["model_call_cursor"]), None)
    return ("triggered", node) if node else ("missing_exact_checkpoint", None)


def intervention(repo, node, config_path):
    state = repo.load_agent(node["id"])
    settings = state["model_state"]["config"]
    settings["model_kwargs"]["forkevo_error_feedback"] = True
    name = state["model_state"]["type"]
    env = state["config"]["environment"] | {
        "image": repo.base(node["base_id"])["contract"]["image_id"]}
    effective = configured(make_model(settings, name), state["config"]["agent"], env)
    old = repo.load_agent(node["id"])
    target = repo.create_revision(revision_manifest(effective))
    changes = repo.differences({"config":old["config"], "revision":old["revision"]},
                               {"config":effective, "revision":revision()})
    config_path.write_text(yaml.safe_dump({"model":settings | {"model_class":name}}))
    return repo.create_intervention(node["revision_id"], target, changes, "First-error reward accuracy")


def main():
    cohort = json.loads((PREVIOUS/"cohort.json").read_text())
    repo = Repository(OUT/"store")
    status_path = OUT/"paired-status.json"
    rows = json.loads(status_path.read_text()) if status_path.exists() else {}
    for path in sorted((OUT/"prefix").glob("*/checkpoint-evaluation.json")):
        key = path.parent.name
        if key in rows:
            continue
        name = key.rsplit("-",1)[0]
        evaluation = json.loads(path.read_text())
        measured = outcome(evaluation)
        if measured is None:
            rows[key] = {"status":"unmeasurable-prefix"}
        else:
            state, node = paired_source(repo, evaluation)
            row = {"status":state, "prefix_run":measured, "delta":0 if state=="not_triggered" else None}
            if node:
                row["source"] = node["id"]
                for arm in ("baseline","candidate"):
                    dst = OUT/"fork"/f"{key}-{arm}"
                    cached = dst/"checkpoint-evaluation.json"
                    if cached.is_file():
                        report = json.loads(cached.read_text())
                    else:
                        opts = {}
                        if arm == "candidate":
                            cfg = OUT/f"{key}-candidate.yaml"
                            opts = {"config":cfg, "intervention":intervention(repo,node,cfg)}
                        report = run(task=Path(cohort[name]["path"]), store=OUT/"store",
                                     output=dst, checkpoint=node["id"], every=10_000,
                                     tail_policy="discard-in-isolated-clone", **opts)
                    row[arm] = outcome(report, node["id"])
                if row["baseline"] and row["candidate"]:
                    row["delta"] = row["candidate"]["reward"] - row["baseline"]["reward"]
            rows[key] = row
        atomic_json(status_path, rows)


if __name__ == "__main__":
    main()
