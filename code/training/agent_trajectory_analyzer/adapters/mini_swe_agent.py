import json
from typing import Any, Dict, List

from .base import TrajectoryAdapter


def text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in value)
    if isinstance(value, dict):
        return str(value.get("text", json.dumps(value, ensure_ascii=False)))
    return "" if value is None else str(value)


def media_content(value: Any) -> List[Dict[str, Any]]:
    """Keep auditable media metadata without copying large data URLs."""
    result: List[Dict[str, Any]] = []
    if not isinstance(value, list):
        return result
    for index, item in enumerate(value):
        if not isinstance(item, dict) or item.get("type") not in ("image_url", "image", "audio"):
            continue
        payload = item.get("image_url") or item.get("image") or item.get("audio") or ""
        if isinstance(payload, dict):
            payload = payload.get("url") or payload.get("data") or ""
        result.append({"content_index": index, "type": item.get("type"), "encoded_length": len(str(payload))})
    return result


class MiniSweAgentAdapter(TrajectoryAdapter):
    def __init__(self, raw: Dict[str, Any]):
        self.raw = raw

    def messages(self) -> List[Dict[str, Any]]:
        return list(self.raw.get("messages") or [])

    def task(self) -> str:
        for message in self.messages():
            if message.get("role") == "user":
                return text_content(message.get("content"))
        return ""

