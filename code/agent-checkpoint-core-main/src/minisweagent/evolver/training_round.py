"""Persist the outer-loop chain and gate its transition to a new endpoint."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from minisweagent.evolver import cloud
from minisweagent.evolver.analysis import read, save
from minisweagent.evolver.dataset import sha
from minisweagent.evolver.training_guard import require_training


class TrainingRound(BaseModel):
    schema_version: Literal[1] = 1
    parent_model: str
    parent_revision: str
    data_sha256: str
    method: Literal["sft", "dpo"]
    state: Literal["training", "packaged", "published"]
    frozen_endpoint: dict
    dataset: str
    package: str | None = None
    evaluation: str | None = None
    release: str | None = None


def start(data: Path, output: Path, model: str, revision: str, method: str, feedback: Path | None = None,
          max_length: int = 8192, epochs: float = 1.0, accumulation: int = 8) -> TrainingRound:
    require_training()
    output.mkdir(parents=True, exist_ok=False)
    round_ = TrainingRound(parent_model=model, parent_revision=revision, data_sha256=sha(data / "dataset.json"),
                           method=method, state="training", frozen_endpoint=cloud.endpoint_identity(),
                           dataset=str(data.resolve()))
    save(output / "training-round.json", round_.model_dump(mode="json"))
    cloud.train(data, output / "training", model, revision, max_length, epochs, accumulation, method, feedback)
    cloud.package(output / "training", output / "model")
    round_.state = "packaged"
    round_.package = str((output / "model").resolve())
    save(output / "training-round.json", round_.model_dump(mode="json"))
    return round_


def publish(output: Path, baseline: Path, candidate: Path, release: Path) -> TrainingRound:
    require_training()
    path = output / "training-round.json"
    round_ = TrainingRound.model_validate(read(path))
    if round_.state != "packaged" or read(baseline)["endpoint"] != round_.frozen_endpoint:
        raise ValueError("Publish requires an evaluation of the frozen parent and a packaged candidate")
    if sha(Path(round_.dataset) / "dataset.json") != round_.data_sha256:
        raise ValueError("Training dataset changed")
    cloud.promote(output / "training", baseline, candidate, release)
    round_.state = "published"
    round_.evaluation = str(candidate.resolve())
    round_.release = str(release.resolve())
    save(path, round_.model_dump(mode="json"))
    return round_
