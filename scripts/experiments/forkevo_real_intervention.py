"""Prepare an exact, prospective observation-template change for a real run."""
import argparse
from pathlib import Path

import yaml

from minisweagent.mini_checkpoint.agent_adapter import revision
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.tree_cli import configured, make_model, revision_manifest

GUIDANCE = (
    "Before the next tool call, identify the likely cause of any failure above "
    "and change the approach or run a targeted diagnostic instead of repeating the same command."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("policy", choices=["error-only", "always"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo = Repository(args.store)
    node = repo.get_checkpoint(args.checkpoint)
    state = repo.load_agent(args.checkpoint)
    model_settings = dict(state["model_state"]["config"])
    template = model_settings["observation_template"]
    if args.policy == "error-only":
        guidance = "{% if output.returncode != 0 or output.exception_info %}" + GUIDANCE + "{% endif %}"
    else:
        guidance = GUIDANCE
    model_settings["observation_template"] = template + "\n" + guidance
    settings = {"model": model_settings | {"model_class": state["model_state"]["type"]}}
    model = make_model(model_settings, state["model_state"]["type"])
    environment = state["config"]["environment"] | {
        "image": repo.base(node["base_id"])["contract"]["image_id"]}
    effective = configured(model, state["config"]["agent"], environment)
    target = repo.create_revision(revision_manifest(effective))
    changes = repo.differences({"config": state["config"], "revision": state["revision"]},
                               {"config": effective, "revision": revision()})
    intervention = repo.create_intervention(node["revision_id"], target, changes, args.policy)
    args.output.write_text(yaml.safe_dump(settings))
    print(intervention)


if __name__ == "__main__":
    main()
