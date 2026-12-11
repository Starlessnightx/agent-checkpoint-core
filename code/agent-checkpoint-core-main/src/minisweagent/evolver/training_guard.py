"""Opt-in guard for operations that change or publish model weights."""

import os


class TrainingDisabled(ValueError):
    pass


def require_training() -> None:
    if os.getenv("MINI_EVOLVER_ENABLE_TRAINING", "0") != "1":
        raise TrainingDisabled("Evolver model training and publication are frozen. Set MINI_EVOLVER_ENABLE_TRAINING=1 to enable.")
