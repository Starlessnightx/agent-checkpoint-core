import pytest

from agent_repair_grpo.advantages import group_relative_advantages
from agent_repair_grpo.models import (BreakpointSpec, CheckSpec, RepairTask,
                                      RolloutResult)
from agent_repair_grpo.oracles import CheckRegistryOracle
from agent_repair_grpo.reward import BinaryRepairReward


def task():
    return RepairTask(
        task_id="t1", prompt="repair", source_code_path="agent",
        breakpoint=BreakpointSpec(
            breakpoint_id="bp1", checkpoint_path="cp",
            reach_checks=[CheckSpec("metric_truthy", {"key": "reached"})],
            success_checks=[CheckSpec("state_truthy", {"key": "node_ok"})],
            forbidden_checks=[CheckSpec("metric_truthy", {"key": "old_error"})],
        ),
        task_checks=[CheckSpec("state_truthy", {"key": "task_ok"})], max_steps=100,
    )


def rollout(steps=20, node_ok=True, task_ok=True, old_error=False):
    return RolloutResult("t1", "s1", steps, [], {"node_ok": node_ok, "task_ok": task_ok},
                         metrics={"reached": True, "old_error": old_error})


def test_resolved_and_node_fixed_scores_full():
    result = BinaryRepairReward(CheckRegistryOracle(), 0.1).score(task(), rollout(steps=20))
    assert result.node_fixed and result.task_completed
    assert result.step_cost == pytest.approx(0.02)
    assert result.reward == pytest.approx(0.98)


def test_resolved_but_node_unfixed_still_positive():
    # Ground truth (task_ok) must not be overridden by the node heuristic.
    result = BinaryRepairReward(CheckRegistryOracle(), 0.1).score(task(), rollout(node_ok=False))
    assert result.task_completed and not result.node_fixed
    assert result.reward > 0.0
    assert result.reward == pytest.approx(0.48)


def test_node_fixed_but_task_unresolved_is_half():
    scorer = BinaryRepairReward(CheckRegistryOracle(), 0.1)
    result = scorer.score(task(), rollout(steps=1, task_ok=False, node_ok=True))
    assert result.node_fixed and not result.task_completed
    assert result.reward == pytest.approx(0.5 - 0.001)


def test_neither_fixed_nor_resolved_is_zero():
    result = BinaryRepairReward(CheckRegistryOracle()).score(
        task(), rollout(node_ok=False, task_ok=False))
    assert result.reward == 0.0
    assert not result.node_fixed and not result.task_completed


def test_not_evaluated_yields_none():
    # task_ok missing from final_state -> official outcome unknown -> excluded.
    rollout_none = RolloutResult("t1", "s1", 5, [], {"node_ok": True},
                                 metrics={"reached": True, "old_error": False})
    result = BinaryRepairReward(CheckRegistryOracle(), 0.1).score(task(), rollout_none)
    assert result.reward is None
    assert result.task_completed is None


def test_node_only_remains_below_completed():
    scorer = BinaryRepairReward(CheckRegistryOracle(), 0.1)
    node_only = scorer.score(task(), rollout(steps=1, task_ok=False))
    completed = scorer.score(task(), rollout(steps=100, task_ok=True))
    assert node_only.reward < completed.reward


def test_group_advantages_are_centered():
    values = group_relative_advantages([0.0, 0.4, 0.9])
    assert abs(sum(values)) < 1e-7
    assert values[0] < values[1] < values[2]


def test_equal_group_has_zero_advantage():
    assert group_relative_advantages([0.5, 0.5]) == [0.0, 0.0]


def test_none_rewards_excluded_and_marked_none():
    # Ineligible (not-evaluated) samples drop out of normalization; their
    # advantage is None so the trainer skips them.
    adv = group_relative_advantages([0.5, None, 1.0])
    assert adv[1] is None
    assert adv[0] is not None and adv[2] is not None
    assert adv[0] < 0 < adv[2]


def test_all_none_group_is_all_none():
    assert group_relative_advantages([None, None]) == [None, None]
