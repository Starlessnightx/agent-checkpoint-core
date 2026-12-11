from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List

from .models import CheckSpec, OracleResult, RolloutResult


CheckHandler = Callable[[Dict[str, Any], RolloutResult], bool]


class Oracle(ABC):
    @abstractmethod
    def evaluate(self, checks: Iterable[CheckSpec], rollout: RolloutResult) -> OracleResult:
        raise NotImplementedError


class CheckRegistryOracle(Oracle):
    """Safe, extensible registry; no generated Python is executed."""

    def __init__(self) -> None:
        self._handlers: Dict[str, CheckHandler] = {}
        self.register("metric_equals", self._metric_equals)
        self.register("metric_truthy", self._metric_truthy)
        self.register("state_equals", self._state_equals)
        self.register("state_truthy", self._state_truthy)
        self.register("file_exists", self._file_exists)
        self.register("trajectory_event", self._trajectory_event)

    def register(self, name: str, handler: CheckHandler) -> None:
        if not name or name in self._handlers:
            raise ValueError(f"check handler already registered or invalid: {name}")
        self._handlers[name] = handler

    def evaluate(self, checks: Iterable[CheckSpec], rollout: RolloutResult) -> OracleResult:
        evidence: List[Dict[str, Any]] = []
        for spec in checks:
            handler = self._handlers.get(spec.type)
            if handler is None:
                evidence.append({"type": spec.type, "passed": False, "error": "unknown check type"})
                continue
            try:
                passed = bool(handler(spec.params, rollout))
                evidence.append({"type": spec.type, "params": spec.params, "passed": passed})
            except Exception as exc:  # Oracle failure must fail closed.
                evidence.append({"type": spec.type, "params": spec.params, "passed": False,
                                 "error": f"{type(exc).__name__}: {exc}"})
        return OracleResult(passed=bool(evidence) and all(row["passed"] for row in evidence), checks=evidence)

    @staticmethod
    def _metric_equals(params: Dict[str, Any], rollout: RolloutResult) -> bool:
        return rollout.metrics.get(params["key"]) == params["value"]

    @staticmethod
    def _metric_truthy(params: Dict[str, Any], rollout: RolloutResult) -> bool:
        return bool(rollout.metrics.get(params["key"]))

    @staticmethod
    def _state_equals(params: Dict[str, Any], rollout: RolloutResult) -> bool:
        return rollout.final_state.get(params["key"]) == params["value"]

    @staticmethod
    def _state_truthy(params: Dict[str, Any], rollout: RolloutResult) -> bool:
        return bool(rollout.final_state.get(params["key"]))

    @staticmethod
    def _file_exists(params: Dict[str, Any], rollout: RolloutResult) -> bool:
        path = str(params["path"]).format(**rollout.final_state)
        return Path(path).is_file()

    @staticmethod
    def _trajectory_event(params: Dict[str, Any], rollout: RolloutResult) -> bool:
        expected = params["name"]
        return any(step.get("event") == expected for step in rollout.trajectory)


def invert(result: OracleResult) -> OracleResult:
    """Forbidden checks pass only when none of their individual predicates matched."""
    checks = [{**row, "forbidden_matched": bool(row["passed"]), "passed": not row["passed"]}
              for row in result.checks]
    return OracleResult(passed=all(row["passed"] for row in checks), checks=checks)

