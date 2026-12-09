"""Command-line entry points for the Evolver training cycle."""

import json
from pathlib import Path
from typing import Optional

import typer

from minisweagent.evolver import cloud, dataset
from minisweagent.evolver.training_guard import TrainingDisabled, require_training

app = typer.Typer(no_args_is_help=True)


def check_training() -> None:
    try:
        require_training()
    except TrainingDisabled as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("export")
def export_command(rounds: Path, splits: Path, output: Path) -> None:
    """Export actual model interactions and separate execution outcomes."""
    typer.echo(json.dumps(dataset.export(rounds, splits, output), indent=2))


@app.command("export-feedback")
def export_feedback_command(rounds: Path, splits: Path, output: Path) -> None:
    """Export layered execution evidence and observed revision gains."""
    typer.echo(json.dumps(dataset.export_feedback(rounds, splits, output), indent=2))


@app.command("train-round")
def train_round_command(data: Path, output: Path, revision: str, model: str = "Qwen/Qwen3.5-27B",
                        method: str = "sft", feedback: Optional[Path] = None) -> None:
    """Train and package a new version with its frozen parent recorded."""
    check_training()
    from minisweagent.evolver.training_round import start

    typer.echo(start(data, output, model, revision, method, feedback).model_dump_json(indent=2))


@app.command("publish-round")
def publish_round_command(output: Path, baseline: Path, candidate: Path, release: Path) -> None:
    """Complete an outer-loop round after independent model validation."""
    check_training()
    from minisweagent.evolver.training_round import publish

    typer.echo(publish(output, baseline, candidate, release).model_dump_json(indent=2))


@app.command("train")
def train_command(data: Path, output: Path, revision: str, model: str = "Qwen/Qwen3.5-27B",
                  max_length: int = 8192, epochs: float = 1.0, accumulation: int = 8, method: str = "sft",
                  feedback: Optional[Path] = None) -> None:
    """Train the shared Proposer–Reflector adapter on a cloud GPU."""
    check_training()
    typer.echo(json.dumps(cloud.train(data, output, model, revision, max_length, epochs, accumulation, method, feedback), indent=2))


@app.command("package")
def package_command(training: Path, output: Path) -> None:
    """Merge the LoRA adapter and produce weights for a versioned endpoint."""
    check_training()
    typer.echo(json.dumps(cloud.package(training, output), indent=2))


@app.command("evaluate")
def evaluate_command(suite: Path, data: Path, output: Path, model_artifact: Optional[Path] = None) -> None:
    """Run the configured endpoint against the fixed Harbor holdout suite."""
    typer.echo(json.dumps(cloud.evaluate(suite, data, output, model_artifact), indent=2))


@app.command("promote")
def promote_command(training: Path, baseline: Path, candidate: Path, release: Path) -> None:
    """Publish the candidate endpoint pointer after it passes the holdout gate."""
    check_training()
    typer.echo(json.dumps(cloud.promote(training, baseline, candidate, release), indent=2))
