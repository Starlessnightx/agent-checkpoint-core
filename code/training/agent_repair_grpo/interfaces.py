from abc import ABC, abstractmethod
from typing import List, Sequence

from .models import RepairStrategy, RepairTask, RolloutResult, TrainingSample


class RepairPolicy(ABC):
    """Generate actionable strategy text and consume its GRPO training samples.

    Strategy text is passed to a separate coding agent. It should make the
    repair objective and completion conditions clear without prescribing a
    rigid output schema or taking over implementation details.
    """

    @abstractmethod
    def sample(self, task: RepairTask, count: int) -> List[RepairStrategy]:
        raise NotImplementedError

    @abstractmethod
    def update(self, samples: Sequence[TrainingSample]) -> dict:
        raise NotImplementedError


class RepairEnvironment(ABC):
    """Executes a strategy against an isolated copy and replays checkpoint."""

    @abstractmethod
    def rollout(self, task: RepairTask, strategy: RepairStrategy) -> RolloutResult:
        raise NotImplementedError

