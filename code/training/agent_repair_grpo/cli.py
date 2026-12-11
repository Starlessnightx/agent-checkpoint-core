import argparse
import json

from .interfaces import RepairEnvironment, RepairPolicy
from .json_io import load_task
from .plugins import create
from .reward import RewardFunction
from .trainer import OnlineGRPOTrainer, TrainerConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Online GRPO training for agent-code repair")
    parser.add_argument("--task", action="append", required=True, help="Repair-task JSON; repeatable")
    parser.add_argument("--policy-class", required=True,
                        help="Subclass path, for example my_train:LocalPolicy")
    parser.add_argument("--environment-class", required=True,
                        help="Subclass path, for example my_train:CheckpointEnvironment")
    parser.add_argument("--reward-class", required=True,
                        help="Subclass path, for example my_train:RepairReward")
    parser.add_argument("--policy-kwargs", default="{}", help="Constructor kwargs as JSON")
    parser.add_argument("--environment-kwargs", default="{}", help="Constructor kwargs as JSON")
    parser.add_argument("--reward-kwargs", default="{}", help="Constructor kwargs as JSON")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--output-dir", default="training_runs")
    args = parser.parse_args()

    policy = create(args.policy_class, RepairPolicy, json.loads(args.policy_kwargs))
    environment = create(args.environment_class, RepairEnvironment,
                         json.loads(args.environment_kwargs))
    reward = create(args.reward_class, RewardFunction, json.loads(args.reward_kwargs))
    trainer = OnlineGRPOTrainer(
        policy, environment, reward,
        TrainerConfig(args.group_size, args.epochs, args.output_dir),
    )
    trainer.train([load_task(path) for path in args.task])


if __name__ == "__main__":
    main()
