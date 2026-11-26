"""Analyze historical trajectories and verify candidate Harness changes."""

import json
from pathlib import Path
from typing import Optional

import typer

from minisweagent.evolver.analysis import analyze, read, save
from minisweagent.evolver.cloud_cli import app as cloud_app
from minisweagent.evolver.stage_screen import import_archive
from minisweagent.evolver.workflow import linked_selection, model_endpoint, run_round

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
app.add_typer(cloud_app, name="cloud", help="Train, evaluate and release the Evolver model.")


@app.command("search")
def search_command(config: Path, output: Path) -> None:
    """Start an autonomous checkpoint-guided Harness search."""
    from minisweagent.evolver.search_controller import SearchController
    from minisweagent.mini_checkpoint.storage import locked

    output.mkdir(parents=True, exist_ok=True)
    with locked(output):
        result = SearchController(output, config).run()
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("search-study")
def search_study_command(config: Path, output: Path) -> None:
    """Run the five fixed-protocol search ablations."""
    from minisweagent.evolver.experiment import run_search_study

    typer.echo(json.dumps(run_search_study(config, output), ensure_ascii=False, indent=2))


@app.command("search-resume")
def resume_search_command(output: Path) -> None:
    """Resume a recorded search with the same model and task protocol."""
    from minisweagent.evolver.search_controller import SearchController
    from minisweagent.mini_checkpoint.storage import locked

    with locked(output):
        result = SearchController(output).run()
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("dag-inspect")
def dag_inspect_command(output: Path, status: Optional[str] = None, include_history: bool = False) -> None:
    """Inspect retained Harnesses or include the full candidate history."""
    from minisweagent.evolver.harness_dag import HarnessDAG

    typer.echo(json.dumps(HarnessDAG(output).export(status, retained_only=not include_history), ensure_ascii=False, indent=2))


@app.command("analyze")
def analyze_command(trajectory: Path, output: Path, top_k: int = 5) -> None:
    """Export stage-screen evidence from a mini-SWE-agent trajectory."""
    typer.echo(json.dumps(analyze(trajectory, output, top_k), ensure_ascii=False, indent=2))


@app.command("import-stage-screen")
def import_stage_screen_command(archive: Path, output: Path) -> None:
    """Import the evidence bundle used for checkpoint selection."""
    import_archive(archive, output)


@app.command("select")
def select_command(analysis: Path, trajectory: Path, store: Path, source_checkpoint: str,
                   signal: Optional[str] = None) -> None:
    """Inspect real checkpoint boundaries before running a candidate."""
    from minisweagent.mini_checkpoint.repository import Repository

    _, points = linked_selection(analysis, trajectory, Repository(store), source_checkpoint, signal)
    typer.echo(json.dumps(points, ensure_ascii=False, indent=2))


@app.command("index-cases")
def index_cases_command(rounds: Path, output: Path, normal_cases: Optional[Path] = None) -> None:
    """Create a reusable registry of related failures and normal cases."""
    indexed = {}
    for path in sorted(rounds.rglob("case.json")):
        case = read(path)
        if case.get("task_digest") and case.get("full_config") and case.get("kind") == "failure":
            key = (case["mechanism"], case["task_digest"], case["source_checkpoint"])
            indexed.setdefault(key, case)
    normal = read(normal_cases) if normal_cases else []
    for item in normal:
        if item["kind"] != "normal":
            raise ValueError("Normal case manifest must declare kind=normal")
        for field in ("task", "store", "full_config"):
            item[field] = str((normal_cases.parent / item[field]).resolve())
    if output.exists():
        raise FileExistsError(output)
    save(output, list(indexed.values()) + normal)
    typer.echo(str(output))


@app.command("export-round")
def export_round_command(round_dir: Path, output: Path) -> None:
    """Write a local archive containing the round and both execution trajectories."""
    from minisweagent.evolver.replay_bundle import export_round

    typer.echo(json.dumps(export_round(round_dir, output), indent=2))


@app.command("experiment")
def experiment_command(config: Path, output: Path) -> None:
    """Run the fixed-case Reflector-feedback experiment."""
    from minisweagent.evolver.experiment import run_experiment

    typer.echo(json.dumps(run_experiment(config, output), ensure_ascii=False, indent=2))


@app.command("full-validate")
def full_validate_command(manifest: Path, output: Path, repeats: int = 1) -> None:
    """Compare full-task H0/H1 outcomes on a fixed suite."""
    from minisweagent.evolver.full_validator import validate

    typer.echo(validate(manifest, output, repeats).model_dump_json(indent=2))


@app.command("version-tree")
def version_tree_command(rounds: Path) -> None:
    """List Harness version lineage separately from checkpoint lineage."""
    from minisweagent.evolver.version_tree import version_tree

    typer.echo(json.dumps(version_tree(rounds), ensure_ascii=False, indent=2))


@app.command("run")
def run_command(analysis: Path, trajectory: Path, store: Path, source_checkpoint: str, task: Path, output: Path,
                proposal: Optional[Path] = None, full_config: Optional[Path] = None,
                previous: Optional[Path] = None, workspace_context: bool = False,
                case_bank: Optional[Path] = None, max_rounds: int = 1, allow_local_source_patch: bool = False,
                harness_source: Optional[Path] = None, paired: bool = False,
                feedback_mode: str = "paired_structured", selector: str = "patch_aware", selector_seed: int = 0) -> None:
    """Verify a candidate with Harbor, optionally against a fresh baseline fork."""
    if max_rounds < 1 or (max_rounds > 1 and not full_config):
        raise ValueError("Multiple rounds require a positive round limit and a full-task configuration")
    if max_rounds > 1:
        output.mkdir(parents=True, exist_ok=False)
    frozen = model_endpoint() if max_rounds > 1 or not proposal else None
    rounds = []
    for number in range(1, max_rounds + 1):
        destination = output if max_rounds == 1 else output / f"round-{number:03}"
        result = run_round(analysis=analysis, trajectory=trajectory, store=store, source_checkpoint=source_checkpoint,
                           task=task, output=destination, proposal=proposal if number == 1 else None, full_config=full_config, previous=previous,
                           workspace_context=workspace_context, case_bank=case_bank,
                           allow_local_source_patch=allow_local_source_patch, harness_source=harness_source,
                           paired=paired, feedback_mode=feedback_mode, selector=selector, selector_seed=selector_seed,
                           reflect_with_model=max_rounds > 1, frozen_endpoint=frozen)
        previous = destination / "round-result.json"
        rounds.extend(read(destination / "evolution.json")["rounds"])
        if max_rounds > 1:
            save(output / "evolution.json", {"version": 1, "rounds": rounds})
        if result.get("review", {}).get("decision") != "REVISE":
            break
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
