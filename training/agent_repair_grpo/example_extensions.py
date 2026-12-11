from typing import List, Sequence

from .interfaces import RepairEnvironment, RepairPolicy
from .models import RepairStrategy, RepairTask, RolloutResult, TrainingSample
from .oracles import CheckRegistryOracle
from .reward import BinaryRepairReward


class MyReward(BinaryRepairReward):
    """Example reward override without changing trainer code."""

    def __init__(self, max_step_penalty: float = 0.1) -> None:
        super().__init__(CheckRegistryOracle(), max_step_penalty)


class MyPolicy(RepairPolicy):
    """Connect a local model that generates actionable repair strategy text."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path

    def sample(self, task: RepairTask, count: int) -> List[RepairStrategy]:
        # Generate distinct, evidence-grounded instructions for the coding agent.
        raise NotImplementedError("connect local model generation here")

    def update(self, samples: Sequence[TrainingSample]) -> dict:
        raise NotImplementedError("connect optimizer and GRPO loss here")


class MyEnvironment(RepairEnvironment):
    """Replace method body with agent code repair and checkpoint replay."""

    def __init__(self, workspace_root: str) -> None:
        self.workspace_root = workspace_root

    def rollout(self, task: RepairTask, strategy: RepairStrategy) -> RolloutResult:
        raise NotImplementedError("connect agent-checkpoint execution here")
