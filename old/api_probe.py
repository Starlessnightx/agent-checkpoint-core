#!/usr/bin/env python3
import react_agent

result = react_agent.complete([
    {"role": "system", "content": "Return only valid JSON."},
    {"role": "user", "content": "Return an object with ok set to true."},
])
print("api_ok=" + str(result.get("ok") is True).lower())
