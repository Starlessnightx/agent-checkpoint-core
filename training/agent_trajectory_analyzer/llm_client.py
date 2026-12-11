import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional


class BudgetExceeded(RuntimeError):
    pass


class LLMClient:
    def __init__(self, base_url: str = "", api_key: str = "", model: str = "", max_calls: int = 6, timeout: int = 120):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.max_calls = max_calls
        self.timeout = timeout
        self.usage = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": None, "budget_exhausted": False, "errors": []}

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def complete_json(self, system: str, user: str) -> Dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("LLM is not configured")
        if self.usage["llm_calls"] >= self.max_calls:
            self.usage["budget_exhausted"] = True
            raise BudgetExceeded("maximum LLM call budget reached")
        self.usage["llm_calls"] += 1
        # Some OpenAI-compatible gateways do not implement response_format;
        # JSON is enforced by the prompt and validated after receipt.
        payload = {"model": self.model, "temperature": 0, "max_tokens": 4000,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        request = urllib.request.Request(self.base_url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key})
        last_error = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(1 + attempt)
        else:
            self.usage["errors"].append(type(last_error).__name__ + ": " + str(last_error)[:300])
            raise last_error
        usage = data.get("usage") or {}
        self.usage["input_tokens"] += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        self.usage["output_tokens"] += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(x.get("text", "") for x in content if isinstance(x, dict))
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(content)

