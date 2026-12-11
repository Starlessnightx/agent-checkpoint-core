"""Execution and state-export interfaces for alternate Agents."""

from pathlib import Path
from typing import Protocol

from minisweagent.evolver.analysis import read
from minisweagent.evolver.schemas import BranchResult


class ExecutorAdapter(Protocol):
    def run_task(self, **settings) -> dict: ...
    def export_trajectory(self, result: BranchResult) -> dict: ...


class CheckpointBackend(Protocol):
    def load_agent(self, checkpoint_id: str) -> dict: ...
    def ancestors(self, checkpoint_id: str, limit: int = 100) -> list[dict]: ...
    def resolve_restore_plan(self, checkpoint_id: str, *, verify: bool = False) -> dict: ...


class TaskEvaluator(Protocol):
    def evaluate(self, *, task: Path, store: Path, output: Path, checkpoint: str) -> dict: ...


class HarborExecutor:
    def run_task(self, **settings) -> dict:
        from minisweagent.mini_checkpoint.harbor_runner import run

        return run(**settings)

    def export_trajectory(self, result: BranchResult) -> dict:
        if not result.trajectory:
            raise ValueError("Run has no saved trajectory")
        return read(Path(result.trajectory))

    def evaluate(self, *, task: Path, store: Path, output: Path, checkpoint: str) -> dict:
        return self.run_task(task=task, store=store, output=output, checkpoint=checkpoint, verify_only=True)
