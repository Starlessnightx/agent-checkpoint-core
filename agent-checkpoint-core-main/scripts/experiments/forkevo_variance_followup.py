"""Measure how shared checkpoint state affects policy selection under noise."""
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "benchmark_runs/forkevo-pilot"


def sample(rng):
    return rng.random() < 0.7, rng.random()


def reward(state, threshold):
    healthy, draw = state
    return int(healthy and draw < threshold)


def experiment(budget, method, prefix_cost, post_noise):
    mistakes = 0
    pairs = 0
    for seed in range(2000):
        rng = random.Random(seed)
        # Alternate beneficial and harmful patches of equal absolute effect.
        threshold = 0.6 if seed % 2 == 0 else 0.4
        price = prefix_cost + 4 if method == "fork" else 2 * (prefix_cost + 1)
        pairs = budget // price
        delta = 0
        for _ in range(pairs):
            first = sample(rng)
            second = sample(rng) if method == "independent" else first
            if rng.random() < post_noise:
                second = second[0], rng.random()
            delta += reward(second, threshold) - reward(first, 0.5)
        mistakes += (delta > 0) != (threshold > 0.5)
    return dict(budget=budget, method=method, prefix_cost=prefix_cost, post_noise=post_noise, pairs=pairs,
                trials=2000, mistakes=mistakes, regret=0.07 * mistakes / 2000)


if __name__ == "__main__":
    rows = [experiment(b, m, c, n) for c in (1, 8, 32) for b in (128, 512, 2048)
            for m in ("independent", "matched-full", "fork") for n in (0, 0.5, 1)]
    (OUT / "variance-followup.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        print(row)
