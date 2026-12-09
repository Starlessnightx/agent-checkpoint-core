import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from .advantages import group_relative_advantages
from .interfaces import RepairEnvironment, RepairPolicy
from .models import RepairTask, TrainingSample
from .reward import RewardFunction


@dataclass(frozen=True)
class TrainerConfig:
    group_size: int = 8
    epochs: int = 1
    output_dir: str = "training_runs"

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("GRPO group_size must be at least 2")
        if self.epochs < 1:
            raise ValueError("epochs must be positive")


class OnlineGRPOTrainer:
    """Online loop; policy, environment and reward can be replaced independently."""

    def __init__(self, policy: RepairPolicy, environment: RepairEnvironment,
                 reward: RewardFunction, config: Optional[TrainerConfig] = None) -> None:
        self.policy = policy
        self.environment = environment
        self.reward = reward
        self.config = config or TrainerConfig()
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def train(self, tasks: Iterable[RepairTask]) -> List[dict]:
        history: List[dict] = []
        sample_file = self.output_dir / "online_samples.jsonl"
        for epoch in range(self.config.epochs):
            for task in tasks:
                strategies = self.policy.sample(task, self.config.group_size)
                if len(strategies) != self.config.group_size:
                    raise ValueError("policy returned a group with incorrect size")
                samples: List[TrainingSample] = []
                for strategy in strategies:
                    rollout = self.environment.rollout(task, strategy)
                    result = self.reward.score(task, rollout)
                    samples.append(TrainingSample(task, strategy, rollout, result))
                advantages = group_relative_advantages(row.reward.reward for row in samples)
                for row, advantage in zip(samples, advantages):
                    row.advantage = advantage
                update_metrics = self.policy.update(samples)
                record = {
                    "epoch": epoch,
                    "task_id": task.task_id,
                    "rewards": [row.reward.reward for row in samples],
                    "advantages": advantages,
                    "update": update_metrics,
                }
                history.append(record)
                with sample_file.open("a", encoding="utf-8") as stream:
                    for row in samples:
                        stream.write(json.dumps({
                            "epoch": epoch,
                            "task_id": task.task_id,
                            "strategy": asdict(row.strategy),
                            "rollout": row.rollout.to_dict(),
                            "reward": row.reward.to_dict(),
                            "advantage": row.advantage,
                        }, ensure_ascii=False) + "\n")
        (self.output_dir / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        return history

