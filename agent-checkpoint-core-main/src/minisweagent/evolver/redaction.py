"""Remove credentials from persisted or forwarded Evolver evidence."""

import os
import re

SECRET = re.compile(r"(?:lgxj-|sk-(?:proj-)?|gh[pousr]_|github_pat_)[A-Za-z0-9_-]{16,}")


def redact(value):
    if isinstance(value, str):
        from minisweagent.mini_checkpoint.agent_adapter import SECRET as VARIABLE
        for key, secret in os.environ.items():
            if secret and (key == "MINI_EVOLVER_API_KEY" or (len(secret) >= 8 and VARIABLE.search(key))):
                value = value.replace(secret, "[REDACTED]")
        return SECRET.sub("[REDACTED]", value)
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact(item) for item in value)
    if isinstance(value, dict):
        return {redact(key): redact(item) for key, item in value.items()}
    return value
