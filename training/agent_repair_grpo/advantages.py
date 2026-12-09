import math
from typing import Iterable, List, Optional


def group_relative_advantages(
    rewards: Iterable[Optional[float]], epsilon: float = 1e-8
) -> List[Optional[float]]:
    """GRPO group normalization for candidates sampled for the same task.

    ``None`` rewards are ineligible (not-evaluated) samples: they are excluded
    from the mean/std and receive ``None`` advantage so the trainer skips them.
    A group that is entirely ineligible yields all-``None`` advantages.
    """
    rewards = list(rewards)
    if not rewards:
        raise ValueError("reward group cannot be empty")
    eligible = [float(value) for value in rewards if value is not None]
    if not eligible:
        return [None for _ in rewards]
    mean = sum(eligible) / len(eligible)
    variance = sum((value - mean) ** 2 for value in eligible) / len(eligible)
    std = math.sqrt(variance)
    if std < epsilon:
        return [None if value is None else 0.0 for value in rewards]
    return [None if value is None else (value - mean) / (std + epsilon) for value in rewards]
