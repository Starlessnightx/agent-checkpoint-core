from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

from .models import RepairTask, RewardResult, RolloutResult
from .oracles import Oracle, invert


class RewardFunction(ABC):
    """The only contract the trainer knows about rewards."""

    @abstractmethod
    def score(self, task: RepairTask, rollout: RolloutResult) -> RewardResult:
        raise NotImplementedError


@dataclass(frozen=True)
class BinaryRepairReward(RewardFunction):
    """Ground-truth task outcome is primary; node Oracle only adds granularity.

    Base rewards are 0, 0.5, 1.0. The official task verifier (SWE-bench
    ``resolved``) is never overridden by the noisier node heuristic: a resolved
    task always scores >= 0.5, even when the node gate disagrees. The node gate
    only decides 0.5 vs 1.0, and distinguishes "node fixed but task not
    complete" (0.5) from "neither" (0). ``step_cost`` stays capped below 0.5 so
    it cannot reverse the semantic ordering between completion levels. A
    not-yet-evaluated task (``resolved`` is None) yields ``reward=None`` and
    must be excluded from GRPO advantages -- "not evaluated" is not "failed".
    """

    oracle: Oracle
    max_step_penalty: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_step_penalty < 0.5:
            raise ValueError("max_step_penalty must be in [0, 0.5)")

    def _task_outcome(self, task: RepairTask, rollout: RolloutResult) -> Optional[bool]:
        """Tri-state official outcome: True / False / None (not evaluated).

        None is detectable only when a task check reads a metric/state key that
        is absent in the rollout; other check types fall back to the Oracle
        boolean and cannot distinguish "not evaluated" from "failed".
        """
        raw: list = []
        for spec in task.task_checks:
            key = spec.params.get("key")
            if spec.type == "metric_truthy" and key is not None:
                raw.append(rollout.metrics.get(key))
            elif spec.type == "state_truthy" and key is not None:
                raw.append(rollout.final_state.get(key))
            else:
                raw.append(self.oracle.evaluate([spec], rollout).passed)
        if not raw:
            return None
        if any(value is None for value in raw):
            return None
        return all(bool(value) for value in raw)

    def score(self, task: RepairTask, rollout: RolloutResult) -> RewardResult:
        if not rollout.valid:
            return RewardResult(0.0, False, False, 0.0, {"invalid": rollout.error or True})

        reached = self.oracle.evaluate(task.breakpoint.reach_checks, rollout)
        succeeded = self.oracle.evaluate(task.breakpoint.success_checks, rollout)
        forbidden = invert(self.oracle.evaluate(task.breakpoint.forbidden_checks, rollout))
        node_fixed = reached.passed and succeeded.passed and forbidden.passed

        task_completed = self._task_outcome(task, rollout)
        normalized_steps = min(max(rollout.steps, 0) / max(task.max_steps, 1), 1.0)
        step_cost = self.max_step_penalty * normalized_steps
        base_details = {
            "reach": reached.checks,
            "success": succeeded.checks,
            "forbidden": forbidden.checks,
            "node_fixed": node_fixed,
            "normalized_steps": normalized_steps,
            "task_completed_raw": task_completed,
        }

        if task_completed is None:
            # Not evaluated -> no reward signal; excluded from GRPO advantages.
            return RewardResult(None, node_fixed, None, step_cost,
                                {**base_details, "evaluation_status": "not_evaluated"})

        if not task_completed:
            base = 0.5 if node_fixed else 0.0
            reward = max(0.0, base - step_cost) if base else 0.0
            return RewardResult(reward, node_fixed, False, step_cost,
                                {**base_details, "base_reward": base})

        # task_completed True -> reward is never zero.
        base = 1.0 if node_fixed else 0.5
        return RewardResult(max(0.0, base - step_cost), node_fixed, True, step_cost,
                            {**base_details, "base_reward": base,
                             "node_disagreement": not node_fixed})
