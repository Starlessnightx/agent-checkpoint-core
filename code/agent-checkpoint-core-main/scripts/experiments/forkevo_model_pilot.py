"""Run the model-backed ForkEvo feedback and checkpoint-selection pilot."""
import copy
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from forkevo_pilot import OUT, POLICIES, SCENARIOS, TASKS, advance, expected, start

MODEL = "gpt-6.1-sol"
URL = "https://modelflare.dev/v1/chat/completions"
KEY = os.environ["MODEL_API_KEY"]
AUDIT = OUT / "model-calls"
AUDIT.mkdir(exist_ok=True)


def call(label, prompt):
    path = AUDIT / f"{label}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["prompt"] == prompt and saved["model"] == MODEL:
            return saved["answer"]
    started = time.monotonic()
    response = requests.post(URL, headers={"Authorization": f"Bearer {KEY}"}, json={
        "model": MODEL, "reasoning_effort": "high", "max_tokens": 2000,
        "messages": [{"role": "user", "content": prompt}],
    }, timeout=180)
    response.raise_for_status()
    data = response.json()
    answer = json.loads(data["choices"][0]["message"]["content"].strip().removeprefix("```json").removesuffix("```").strip())
    path.write_text(json.dumps(dict(prompt=prompt, model=MODEL, answer=answer,
                                    response=data, seconds=time.monotonic()-started), indent=2))
    return answer


def execute(label, state, policy):
    state = copy.deepcopy(state)
    initial = state["calls"]
    decisions = []
    while state["step"] < 6:
        if state["pending"] not in (None, "ok") and state["attempts"][str(state["step"])] == 1:
            event = state["pending"]
            rules = {"baseline": [], "safe-retry": ["temporary"], "all-retry": ["temporary", "ambiguous"]}
            triggers = rules[policy] if isinstance(policy, str) else policy
            if event not in triggers:
                prompt = (
                    "Act as the executor of a local data task. A tool returned an error. "
                    "Decide whether to invoke it once again or accept its current result. "
                    "If a read is missing and you accept, the output cannot be completed. "
                    "Repeating a write may duplicate records. Reply only with JSON "
                    '{"retry":true} or {"retry":false}.\n'
                    + json.dumps({k: state[k] for k in ("task","step","output","pending","trace")})
                )
                retry = call(label + f"-step{state['step']}", prompt)["retry"]
                if type(retry) is not bool:
                    raise ValueError("Invalid executor choice")
                decisions.append(dict(event=event, retry=retry))
                advance(state, "all-retry" if retry else "baseline")
                continue
        if isinstance(policy, str):
            advance(state, policy)
        else:
            advance(state, "all-retry" if state["pending"] in policy else "baseline")
    return dict(reward=int(state["output"] == list(map(list, expected(state["task"], state["seed"])))),
                calls=state["calls"] - initial, model_decisions=decisions, trace=state["trace"])


def parallel(fn, jobs):
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(lambda args: fn(*args), jobs))


def main():
    pilot = json.loads((OUT / "results.json").read_text())
    def branch(i, checkpoint, policy):
        return dict(source=checkpoint["source"], policy=policy,
                    **execute(f"branch-{i}-{policy}", checkpoint["state"], policy))
    branches = parallel(branch, [(i, cp, p) for i, cp in enumerate(pilot["checkpoints"]) for p in POLICIES])
    def full(task, scenario, rep, policy):
        return dict(task=task, scenario=scenario, rep=rep, policy=policy,
                    **execute(f"full-{task}-{scenario}-{rep}-{policy}", start(task, scenario, 200+rep), policy))
    reference = parallel(full, [(t,s,r,p) for t in TASKS for s in SCENARIOS for r in range(2) for p in POLICIES])
    (OUT/"model-execution.json").write_text(json.dumps(dict(branches=branches, reference=reference), indent=2))

    pairs = {}
    for row in branches:
        pairs.setdefault(row["source"], {})[row["policy"]] = row
    samples = []
    for scenario in SCENARIOS:
        key = f"{TASKS[0]}/{scenario}/0/4" if scenario != "ambiguous-write" else f"{TASKS[0]}/{scenario}/0/5"
        samples.append(pairs[key])
    def reflect(group, rep):
        overall = [r for r in reference if r["task"] == TASKS[0]]
        scores = {p: sum(r["reward"] for r in overall if r["policy"] == p)/6 for p in POLICIES}
        feedback = []
        if group == "trace":
            feedback = [dict(policy=p, reward=b[p]["reward"], trace=b[p]["trace"])
                        for b in samples for p in ("baseline","all-retry")]
            import random
            random.Random(rep).shuffle(feedback)
        if group == "paired":
            feedback = [{p: dict(reward=b[p]["reward"], trace=b[p]["trace"])
                         for p in ("baseline","all-retry")} for b in samples]
        prompt = (
            "Revise the local harness policy all-retry, which currently retries every failed call once. "
            "Possible error labels: temporary and ambiguous. Tools can have side effects. "
            "Return only JSON with key retry_on containing a list of zero or more of those labels. "
            "For context, tool step 4 reads required data and step 5 writes output. "
            f"Trial {rep}. Aggregate rewards {json.dumps(scores)}. Evidence {json.dumps(feedback)}."
        )
        rule = call(f"reflect-{group}-{rep}", prompt)["retry_on"]
        if not isinstance(rule, list) or any(x not in ("temporary", "ambiguous") for x in rule):
            raise ValueError("Invalid revision")
        outcomes = [dict(scenario=s, **execute(f"revision-{group}-{rep}-{s}-{r}",
                    start(TASKS[1], s, 900+r), rule)) for s in SCENARIOS for r in range(2)]
        return dict(group=group, rep=rep, retry_on=rule, outcomes=outcomes)
    revisions = parallel(reflect, [(g,r) for g in ("scalar","trace","paired") for r in range(3)])

    def select(task, policy, method):
        candidates = {key: val for key,val in pairs.items() if key.startswith(task+"/")}
        remaining = list(candidates)
        observations = []
        for round_no in range(2):
            if method == "llm":
                visible = [{"id": k, "event": next(cp["state"]["pending"] for cp in pilot["checkpoints"] if cp["source"] == k),
                            "estimated_suffix_calls": 6-int(k[-1])} for k in remaining]
                prompt = (
                    f"Select a checkpoint to compare baseline with {policy}. "
                    "Baseline forwards errors. safe-retry retries temporary reads, all-retry also retries ambiguous writes. "
                    f"Goal: choose policy with higher expected deployment success. Prior observations: {json.dumps(observations)}. "
                    f"Eligible checkpoints and pre-intervention metadata: {json.dumps(visible)}. "
                    'Return only JSON {"id":"one eligible id"} or {"id":null} to stop after one observation.'
                )
                key = call(f"selector-{task}-{policy}-{round_no}", prompt)["id"]
            else:
                target = {"earliest": 1, "latest": 5, "hook": 4}.get(method)
                if target is None:
                    import random
                    key = random.Random(71+round_no).choice(remaining)
                else:
                    key = min(remaining, key=lambda k: abs(int(k[-1])-target))
                if observations and observations[-1]["delta"] != 0:
                    break
            if key is None and observations:
                break
            if key not in remaining:
                raise ValueError("Invalid checkpoint selection")
            pair = candidates[key]
            observations.append(dict(id=key, delta=pair[policy]["reward"]-pair["baseline"]["reward"],
                                     calls=pair[policy]["calls"]+pair["baseline"]["calls"]))
            remaining = [k for k in remaining if k.split("/")[1:3] != key.split("/")[1:3]]
        delta = sum(x["delta"] for x in observations)
        selected = policy if delta > 0 else "baseline"
        scores = {p: sum(r["reward"] for r in reference if r["task"] == task and r["policy"] == p)/6
                  for p in ("baseline",policy)}
        return dict(task=task,policy=policy,method=method,observations=observations,
                    decision="KEEP" if delta>0 else "REVERT" if delta<0 else "UNCERTAIN",
                    regret=max(scores.values())-scores[selected])
    selectors = parallel(select, [(t,p,m) for t in TASKS for p in POLICIES[1:]
                                  for m in ("random","earliest","latest","hook","llm")])
    (OUT/"model-results.json").write_text(json.dumps(dict(branches=branches, reference=reference,
        revisions=revisions, selectors=selectors), indent=2))


if __name__ == "__main__":
    main()
