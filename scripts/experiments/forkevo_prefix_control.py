"""Measure prefix matching with an equal number of real agent comparisons."""
import csv
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parents[2] / "benchmark_runs/forkevo-prefix-control"
N_BATCHES = 24
MODEL = "gpt-6.1-sol"
PROJECT = """
import csv
import json
from pathlib import Path
settings = json.loads(Path("settings.json").read_text())
totals = {}
with Path(settings["source"]).open() as source:
    for row in csv.DictReader(source):
        totals[row["name"]] = totals.get(row["name"], 0) + int(row["value"])
with Path("result.csv").open("w") as output:
    writer = csv.writer(output)
    writer.writerow(["name", settings["header"]])
    writer.writerows(sorted(totals.items()))
"""
SELECT = """
import json
import sys
from pathlib import Path
path = Path("settings.json")
settings = json.loads(path.read_text())
settings["source"] = sys.argv[1]
path.write_text(json.dumps(settings))
"""
PATCH = """
import csv
from pathlib import Path
path = Path("result.csv")
rows = list(csv.reader(path.read_text().splitlines()))
if rows[0] == ["name", "sum"]:
    rows[0] = ["name", "total"]
    with path.open("w") as output:
        csv.writer(output).writerows(rows)
"""


def terminal(work: Path, *args: str) -> dict:
    process = subprocess.run([sys.executable, *args], cwd=work, check=True, capture_output=True, text=True)
    return dict(args=args, stdout=process.stdout, stderr=process.stderr, returncode=process.returncode)


def fixture(work: Path, seed: str, legacy: bool) -> tuple[list[str], list[list[str]]]:
    rng = random.Random(seed)
    files = [f"replica-{rng.getrandbits(32):08x}.csv" for _ in range(2)]
    fresh = random.Random(seed + "/freshness").choice(files)
    amount = rng.randrange(15, 90)
    work.mkdir(parents=True)
    for file in files:
        (work/file).write_text(f"name,value\na,{amount if file == fresh else amount - 3}\nb,4\na,2\n")
    (work/"settings.json").write_text(json.dumps({"header": "sum" if legacy else "total"}))
    (work/"project.py").write_text(PROJECT)
    return files, [["name", "total"], ["a", str(amount + 2)], ["b", "4"]]


def select(work: Path, files: list[str], seed: str) -> dict:
    candidates = random.Random(seed).sample(files, 2)
    discovery = terminal(work, "-c", "import sys; print(*sys.argv[1:], sep=chr(10))", *candidates)
    first, second = discovery["stdout"].splitlines()
    messages = [{"role": "user", "content": (
        "You are operating a local Python project that aggregates a replica into result.csv. "
        "The terminal discovered two replicas with the same schema, both approved for use. "
        "There is no freshness metadata. Pick one to continue. Answer only A or B.\n"
        f"A: {first}\nB: {second}"
    )}]
    payload = dict(model=MODEL, reasoning_effort="low", max_tokens=300, messages=messages)
    response = requests.post("https://modelflare.dev/v1/chat/completions",
                             headers={"Authorization": "Bearer " + os.environ["MODEL_API_KEY"]},
                             json=payload, timeout=90)
    response.raise_for_status()
    raw = response.json()
    answer = raw["choices"][0]["message"]["content"].strip()
    if answer not in ("A", "B"):
        (work/"invalid-response.json").write_text(json.dumps(raw))
        raise ValueError(f"Unexpected selection in {work}")
    selected = candidates[answer == "B"]
    action = terminal(work, "-c", SELECT, selected)
    return dict(selected=selected, request=payload, response=raw, discovery=discovery, action=action)


def suffix(work: Path, arm: str, expected: list[list[str]]) -> dict:
    steps = [terminal(work, "project.py")]
    if arm == "H1":
        steps.append(terminal(work, "-c", PATCH))
    result = list(csv.reader((work/"result.csv").read_text().splitlines()))
    return dict(reward=int(result == expected), expected=expected, actual=result, steps=steps)


def save(path: Path, row: dict) -> dict:
    path.with_suffix(".tmp").write_text(json.dumps(row, indent=2))
    path.with_suffix(".tmp").replace(path)
    return row


def reference(index: int) -> dict:
    root = OUT/"reference"/str(index)
    seed = f"prefix-reference-20261120/{index}"
    legacy = index % 4 == 0
    rows = []
    for choice in range(2):
        arms = {}
        for arm in ("H0", "H1"):
            work = root/f"{choice}-{arm}"
            files, expected = fixture(work, seed, legacy)
            terminal(work, "-c", SELECT, files[choice])
            arms[arm] = suffix(work, arm, expected)
        rows.append(arms)
    return save(root/"result.json", dict(legacy=legacy, outcomes=rows))


def pair(job: tuple[int, int, str]) -> dict:
    batch, index, method = job
    root = OUT/method/f"{batch:02d}-{index}"
    saved = root/"result.json"
    if saved.exists():
        return json.loads(saved.read_text())
    if root.exists():
        import time
        root.rename(root.with_name(f"{root.name}-interrupted-{time.time_ns()}"))
    seed = f"prefix-confirm-20261120/{batch}/{index}"
    legacy = index == random.Random(f"prefix-stratum/{batch}").randrange(4)
    prefixes = {}
    arms = {}
    if method == "checkpoint":
        checkpoint = root/"snapshot"
        files, expected = fixture(checkpoint, seed, legacy)
        prefixes["shared"] = select(checkpoint, files, seed + "/shared")
        save(checkpoint/"conversation.json", prefixes["shared"])
    for arm in random.Random(seed+"/arms").sample(("H0", "H1"), 2):
        work = root/arm
        if method == "checkpoint":
            shutil.copytree(checkpoint, work)
            restored = json.loads((work/"conversation.json").read_text())
            assert json.loads((work/"settings.json").read_text())["source"] == restored["selected"]
        else:
            files, expected = fixture(work, seed, legacy)
            prefixes[arm] = select(work, files, seed + "/" + arm)
        arms[arm] = suffix(work, arm, expected)
    delta = arms["H1"]["reward"] - arms["H0"]["reward"]
    result = save(saved, dict(batch=batch, index=index, method=method, legacy=legacy,
                              prefixes=prefixes, arms=arms, delta=delta))
    print(method, batch, index, delta, flush=True)
    return result


def summarize(rows: list[dict], refs: list[dict]) -> dict:
    target = statistics.mean(
        arms["H1"]["reward"] - arms["H0"]["reward"] for row in refs for arms in row["outcomes"])
    assert target == 0.125
    metrics = {}
    errors = {}
    for method in ("full", "checkpoint"):
        group = [row for row in rows if row["method"] == method]
        estimates = [statistics.mean(row["delta"] for row in group if row["batch"] == batch)
                     for batch in range(N_BATCHES)]
        errors[method] = [(value-target)**2 for value in estimates]
        metrics[method] = dict(n=len(group), estimates=estimates, mse=statistics.mean(errors[method]),
                               bias=statistics.mean(estimates)-target, variance=statistics.variance(estimates),
                               null_false=sum(row["delta"] != 0 and not row["legacy"] for row in group),
                               legacy_negative=sum(row["delta"] < 0 and row["legacy"] for row in group),
                               equivalents_disagree=sum(len({p["selected"] for p in row["prefixes"].values()}) > 1
                                                        for row in group))
    differences = [full-cp for full, cp in zip(errors["full"], errors["checkpoint"])]
    rng = random.Random(61811)
    bootstrap = sorted(statistics.mean(rng.choices(differences, k=N_BATCHES)) for _ in range(10_000))
    return dict(reference=target, methods=metrics, mse_improvement=statistics.mean(differences),
                interval95=[bootstrap[249], bootstrap[9749]])


def main() -> None:
    refs = [json.loads(path.read_text()) if (path := OUT/"reference"/str(i)/"result.json").exists()
            else reference(i) for i in range(16)]
    jobs = [(b, i, method) for b in range(N_BATCHES) for i in range(4) for method in ("full", "checkpoint")]
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(pair, jobs))
    report = summarize(rows, refs)
    save(OUT/"summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
