import json
import subprocess
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import List, Sequence

from .interfaces import RepairEnvironment, RepairPolicy
from .models import RepairStrategy, RepairTask, RolloutResult, TrainingSample
from .strategy_prompt import STRATEGY_GENERATION_INSTRUCTION


class CommandRepairEnvironment(RepairEnvironment):
    """Language-neutral environment adapter using JSON over stdin/stdout.

    The command owns code-copying, repair execution and checkpoint replay. It
    receives one JSON request on stdin and must print one RolloutResult JSON.
    """

    def __init__(self, command: Sequence[str], timeout_seconds: int = 1800,
                 working_directory: str = ".") -> None:
        if not command:
            raise ValueError("environment command cannot be empty")
        self.command = list(command)
        self.timeout_seconds = timeout_seconds
        self.working_directory = Path(working_directory)

    def rollout(self, task: RepairTask, strategy: RepairStrategy) -> RolloutResult:
        request = json.dumps({"task": asdict(task), "strategy": asdict(strategy)}, ensure_ascii=False)
        try:
            completed = subprocess.run(
                self.command, input=request, text=True, encoding="utf-8",
                capture_output=True, timeout=self.timeout_seconds,
                cwd=str(self.working_directory), check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(completed.stderr.strip() or f"exit code {completed.returncode}")
            value = json.loads(completed.stdout)
            return RolloutResult(**value)
        except Exception as exc:
            return RolloutResult(task.task_id, strategy.strategy_id, 0, [], {}, valid=False,
                                 error=f"{type(exc).__name__}: {exc}")


class HTTPRepairPolicy(RepairPolicy):
    """Adapter for a model-training service exposing /sample and /update.

    This keeps CUDA/model state outside the orchestration process and allows
    vLLM, Transformers, TRL or another backend to evolve independently.
    """

    def __init__(self, base_url: str, timeout_seconds: int = 600) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _post(self, path: str, value: dict) -> dict:
        request = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(value, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))

    def sample(self, task: RepairTask, count: int) -> List[RepairStrategy]:
        value = self._post("/sample", {
            "task": asdict(task),
            "count": count,
            "strategy_instruction": STRATEGY_GENERATION_INSTRUCTION,
        })
        return [RepairStrategy(**row) for row in value["strategies"]]

    def update(self, samples: Sequence[TrainingSample]) -> dict:
        rows = []
        for sample in samples:
            rows.append({
                "task": asdict(sample.task), "strategy": asdict(sample.strategy),
                "rollout": sample.rollout.to_dict(), "reward": sample.reward.to_dict(),
                "advantage": sample.advantage,
            })
        return self._post("/update", {"samples": rows})
