"""Collect independent, unfiltered prefixes for the reward-accuracy experiment."""
import json
import os
from pathlib import Path

from forkevo_real_baselines import OUT as PREVIOUS
from forkevo_real_matrix import run

OUT = PREVIOUS.with_name("forkevo-reward-accuracy")
TASKS = ("mendota-ice-phenology", "symbolic-regression")


def main():
    cohort = json.loads((PREVIOUS/"cohort.json").read_text())
    reps = int(os.environ.get("FORKEVO_PREFIX_REPS", "2"))
    for index in range(reps):
        for task in TASKS:
            row = cohort[task]
            dest = OUT/"prefix"/f"{task}-{index:02d}"
            result = dest/"checkpoint-evaluation.json"
            if result.is_file():
                continue
            run(task=Path(row["path"]), store=OUT/"store", output=dest,
                config=Path(row["config"]), every=1)


if __name__ == "__main__":
    main()
