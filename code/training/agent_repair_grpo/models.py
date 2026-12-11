from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class CheckSpec:
    """Declarative check interpreted by an Oracle implementation."""

    type: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BreakpointSpec:
    breakpoint_id: str
    checkpoint_path: str
    reach_checks: List[CheckSpec]
    success_checks: List[CheckSpec]
    forbidden_checks: List[CheckSpec]


@dataclass(frozen=True)
class RepairTask:
    task_id: str
    prompt: str
    source_code_path: str
    breakpoint: BreakpointSpec
    task_checks: List[CheckSpec]
    max_steps: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RepairStrategy:
    strategy_id: str
    text: str
    policy_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RolloutResult:
    task_id: str
    strategy_id: str
    steps: int
    trajectory: List[Dict[str, Any]]
    final_state: Dict[str, Any]
    modified_code_path: Optional[str] = None
    valid: bool = True
    error: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OracleResult:
    passed: bool
    checks: List[Dict[str, Any]]


@dataclass(frozen=True)
class RewardResult:
    # reward is None when the official task verifier has not produced a result
    # yet; such samples are ineligible and must be excluded from GRPO advantages.
    reward: Optional[float]
    node_fixed: bool
    task_completed: Optional[bool]
    step_cost: float
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingSample:
    task: RepairTask
    strategy: RepairStrategy
    rollout: RolloutResult
    reward: RewardResult
    advantage: float = 0.0
