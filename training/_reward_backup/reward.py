from abc import ABC, abstractmethod
from dataclasses import dataclass

from .models import RepairTask, RewardResult, RolloutResult
from .oracles import Oracle, invert


class RewardFunction(ABC):
    """The only contract the trainer knows about rewards."""

    @abstractmethod
    def score(self, task: RepairTask, rollout: RolloutResult) -> RewardResult:
        raise NotImplementedError


@dataclass(frozen=True)
class BinaryRepairReward(RewardFunction):
    """Hard node gate + task completion + bounded step tie-breaker.

    Base rewards are 0, 0.5, 1.0. Step penalty is capped below 0.5 so it
    cannot reverse the semantic ordering between completion levels.
    """

    oracle: Oracle
    max_step_penalty: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_step_penalty < 0.5:
            raise ValueError("max_step_penalty must be in [0, 0.5)")

    def score(self, task: RepairTask, rollout: RolloutResult) -> RewardResult:
        if not rollout.valid:
            return RewardResult(0.0, False, False, 0.0, {"invalid": rollout.error or True})

        reached = self.oracle.evaluate(task.breakpoint.reach_checks, rollout)
        succeeded = self.oracle.evaluate(task.breakpoint.success_checks, rollout)
        forbidden = invert(self.oracle.evaluate(task.breakpoint.forbidden_checks, rollout))
        node_fixed = reached.passed and succeeded.passed and forbidden.passed

        if not node_fixed:
            return RewardResult(0.0, False, False, 0.0, {
                "reach": reached.checks, "success": succeeded.checks, "forbidden": forbidden.checks,
            })

        task_result = self.oracle.evaluate(task.task_checks, rollout)
        task_completed = task_result.passed
        normalized_steps = min(max(rollout.steps, 0) / max(task.max_steps, 1), 1.0)
        step_cost = self.max_step_penalty * normalized_steps
        base_reward = 1.0 if task_completed else 0.5
        reward = max(0.0, base_reward - step_cost)
        return RewardResult(reward, True, task_completed, step_cost, {
            "base_reward": base_reward,
            "normalized_steps": normalized_steps,
            "reach": reached.checks,
            "success": succeeded.checks,
            "forbidden": forbidden.checks,
            "task": task_result.checks,
        })

