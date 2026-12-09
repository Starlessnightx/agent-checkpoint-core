import hashlib
import json
from typing import Any, Dict

DEFAULTS: Dict[str, Any] = {
    "parser": {"max_observation_chars_for_summary": 1800},
    "segment": {"max_steps_per_segment_fallback": 15},
    "graph": {"max_error_window": 3, "max_output_lookback": 30},
    "screen": {"max_anchors": 12, "semantic_scan": True},
    "diagnose": {"max_hops": 6, "max_nodes_per_anchor": 12, "top_k": 5},
    "llm": {"max_calls_per_trajectory": 6, "temperature": 0},
}


def config_hash(config: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]

