"""Collect disjoint full-run reference and evaluation arms."""
import json
import os
import random
from pathlib import Path

import yaml

from forkevo_reward_prefix import OUT, PREVIOUS, TASKS, run


def main():
    cohort = json.loads((PREVIOUS/"cohort.json").read_text())
    counts = {"reference": int(os.environ.get("FORKEVO_REFERENCE_REPS", "2")),
              "independent": int(os.environ.get("FORKEVO_EVAL_REPS", "2")),
              "matched-seed": int(os.environ.get("FORKEVO_EVAL_REPS", "2"))}
    for phase, repetitions in counts.items():
        for rep in range(repetitions):
            for task_index, task in enumerate(TASKS):
                arms = ["baseline", "candidate"]
                random.Random(f"{phase}/{task}/{rep}").shuffle(arms)
                for arm in arms:
                    settings = yaml.safe_load(Path(cohort[task]["config"]).read_text())
                    settings["model"]["model_kwargs"]["forkevo_error_feedback"] = arm == "candidate"
                    if phase == "matched-seed":
                        settings["model"]["model_kwargs"]["seed"] = 912000 + 10000*task_index + rep
                    label = f"{task}-{arm}-{rep:03d}"
                    configs = OUT/"configs"/phase
                    configs.mkdir(parents=True, exist_ok=True)
                    config = configs/f"{label}.yaml"
                    config.write_text(yaml.safe_dump(settings))
                    output = OUT/phase/label
                    if not (output/"checkpoint-evaluation.json").is_file():
                        run(task=Path(cohort[task]["path"]),store=OUT/"store",
                            output=output,config=config,every=10_000)


if __name__ == "__main__":
    main()
