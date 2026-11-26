"""Collect verified scores, including retries on the same immutable endpoint."""
import json

from forkevo_tbench2_paired import N, OUT, save, score, summarize


def collect() -> None:
    trials = OUT / "trials"
    pairs, missing = [], []
    for group in ("reference", "full", "checkpoint"):
        for index in range(N):
            arms, sources = {}, set()
            for arm in ("H0", "H1"):
                directory = trials / f"{group}-{index}-{arm}"
                paths = [directory, directory.with_name(directory.name + "-budget-verifier")]
                paths.extend(sorted(trials.glob(directory.name + "-*")))
                for path in paths:
                    marker = path / "checkpoint-evaluation.json"
                    if marker.exists():
                        try:
                            evaluated = score(json.loads(marker.read_text()))
                            home = path
                            while not (home / "agent/checkpoint-work/request.json").exists() or json.loads(
                                    (home / "agent/checkpoint-work/request.json").read_text())["mode"] == "verify":
                                home = home.with_name(home.name.rsplit("-", 1)[0])
                            request = json.loads((home / "agent/checkpoint-work/request.json").read_text())
                            sources.add(request["checkpoint"])
                            arms[arm] = evaluated | {"run_output": str(home)}
                            break
                        except ValueError:
                            continue
                if arm not in arms:
                    missing.append(directory.name)
            if len(arms) != 2:
                continue
            assert len(sources) == 1
            source, = sources
            assert bool(source) == (group == "checkpoint")
            pairs.append(dict(group=group, index=index, source_checkpoint=source, **arms))
    if missing:
        save(OUT / "observed-pairs.json", {"pairs": pairs, "missing": missing})
        print(f"{len(pairs)}/{3*N} complete pairs. Missing valid verifier results:", ", ".join(missing))
        return
    save(OUT / "reconciled-pairs.json", pairs)
    save(OUT / "reconciled-summary.json", summarize(pairs))


if __name__ == "__main__":
    collect()
