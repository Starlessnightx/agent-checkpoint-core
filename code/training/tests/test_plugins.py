import pytest

from agent_repair_grpo.interfaces import RepairPolicy
from agent_repair_grpo.plugins import load_class


def test_load_class_enforces_interface():
    value = load_class("agent_repair_grpo.example_extensions:MyPolicy", RepairPolicy)
    assert issubclass(value, RepairPolicy)


def test_load_class_rejects_wrong_interface():
    with pytest.raises(TypeError):
        load_class("agent_repair_grpo.example_extensions:MyReward", RepairPolicy)
