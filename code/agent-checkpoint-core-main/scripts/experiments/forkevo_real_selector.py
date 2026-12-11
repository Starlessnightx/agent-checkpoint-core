"""Reveal measured checkpoint outcomes only after a selector chooses a point."""
import json
import random
from pathlib import Path
from statistics import mean

import forkevo_model_pilot as model
from forkevo_real_analysis import outcome
from forkevo_real_baselines import OUT
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import atomic_json


def main():
    raw = json.loads((OUT/"matrix-status.json").read_text())
    repo = Repository(OUT/"store")
    model.AUDIT = OUT/"selector-calls"
    model.AUDIT.mkdir(exist_ok=True)
    results = []
    budget = 300_000
    for task in sorted({key.split("/")[0] for key in raw}):
        points = list(dict.fromkeys(key.split("/")[2] for key in raw
                                   if key.startswith(task+"/") and key.split("/")[2] != "full"))
        metadata = {}
        for cp in points:
            node = repo.get_checkpoint(cp)
            state = repo.load_agent(cp)
            last_tool = next((m for m in reversed(state["messages"]) if m["role"]=="tool"), {})
            metadata[cp] = dict(calls=node["model_call_count"], returncode=last_tool.get("extra",{}).get("returncode"))
        for policy in ("error-only","always"):
            versions = ("baseline",policy)
            refs = {p:[outcome(raw.get(f"{task}/{p}/full/{i}", {})) for i in (2,3)] for p in versions}
            if not points or any(x is None for rr in refs.values() for x in rr):
                continue
            reference = {p:mean(x["reward"] for x in rr) for p,rr in refs.items()}
            for method in ("random","early","late","hook","llm"):
                remaining = points.copy()
                observations, spent = [], 0
                for i in range(min(2,len(points))):
                    if not remaining:
                        break
                    if method == "llm":
                        label = f"{task}-{policy}-{i}"
                        answer = model.call(label, "Select a checkpoint to evaluate this harness tool-feedback patch: "
                                            + policy + ". Choose based on progress and observed tool return codes. "
                                            "Reply only with JSON {\"checkpoint\":\"ID\"}. After one observation, "
                                            "null may be used to stop.\n" + json.dumps({
                                                "available":{k:metadata[k] for k in remaining},
                                                "observations":observations}))
                        spent += json.loads((model.AUDIT/f"{label}.json").read_text())["response"]["usage"]["total_tokens"]
                        cp = answer.get("checkpoint") if isinstance(answer, dict) else None
                        if cp not in remaining:
                            break
                    else:
                        if observations and observations[-1].get("delta") not in (None,0):
                            break
                        cp = {"early": lambda:remaining[0], "late":lambda:remaining[-1],
                              "random":lambda:random.Random(71+i).choice(remaining),
                              "hook":lambda:next((k for k in reversed(remaining)
                                    if metadata[k]["returncode"] not in (None,0)), remaining[-1])}[method]()
                    remaining.remove(cp)
                    pair = [outcome(raw.get(f"{task}/{p}/{cp}/0",{})) for p in versions]
                    tokens = sum(x["tokens"] for x in pair if x is not None)
                    spent += tokens
                    if spent > budget:
                        observations.append(dict(checkpoint=cp, delta=None, tokens=tokens, over_budget=True))
                        break
                    delta = None if any(x is None for x in pair) else pair[1]["reward"]-pair[0]["reward"]
                    observations.append(dict(checkpoint=cp, delta=delta, tokens=tokens))
                delta = sum(x["delta"] or 0 for x in observations)
                selected = policy if delta>0 else "baseline"
                results.append(dict(task=task, policy=policy, method=method, tokens=spent, budget=budget,
                                    observations=observations, reference=reference,
                                    decision="KEEP" if delta>0 else "REVERT" if delta<0 else "UNCERTAIN",
                                    regret=max(reference.values())-reference[selected]))
                atomic_json(OUT/"selector-results.json", results)


if __name__ == "__main__":
    main()
