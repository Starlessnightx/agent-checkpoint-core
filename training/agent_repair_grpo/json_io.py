import json
from pathlib import Path
from typing import Any, Dict

from .models import BreakpointSpec, CheckSpec, RepairTask


def load_task(path: str) -> RepairTask:
    value: Dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    bp = value["breakpoint"]
    breakpoint = BreakpointSpec(
        breakpoint_id=bp["breakpoint_id"],
        checkpoint_path=bp["checkpoint_path"],
        reach_checks=[CheckSpec(**row) for row in bp["reach_checks"]],
        success_checks=[CheckSpec(**row) for row in bp["success_checks"]],
        forbidden_checks=[CheckSpec(**row) for row in bp["forbidden_checks"]],
    )
    return RepairTask(
        task_id=value["task_id"], prompt=value["prompt"],
        source_code_path=value["source_code_path"], breakpoint=breakpoint,
        task_checks=[CheckSpec(**row) for row in value["task_checks"]],
        max_steps=int(value["max_steps"]), metadata=value.get("metadata", {}),
    )
