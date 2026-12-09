"""Frozen, audited model calls with recoverable receipts."""

from pathlib import Path

from minisweagent.evolver.analysis import read, save
from minisweagent.evolver.harness_dag import identity
from minisweagent.evolver.redaction import redact as redact
from minisweagent.evolver.workflow import ModelTransportError, ask_evolver


class ModelBudget(RuntimeError):
    pass


class SearchModel:
    def __init__(self, root: Path, endpoint: dict, retries: int, maximum: int, timeout: float = 120):
        self.root, self.endpoint, self.retries, self.maximum = root, endpoint, retries, maximum
        self.timeout = timeout
        self.root.mkdir(parents=True, exist_ok=True)

    def usage(self) -> tuple[int, int]:
        calls = tokens = 0
        for path in self.root.glob("*.json"):
            for entry in read(path)["audit"]:
                calls += 1
                tokens += (entry.get("usage") or {}).get("total_tokens", 0) or 0
        return calls, tokens

    def scope(self, scope: str):
        def invoke(operation, role, prompt, context, validator):
            context = redact(context)
            key = identity([scope, operation, role, prompt, context, self.endpoint])
            path = self.root / f"{key}.json"
            saved = read(path) if path.is_file() else {}
            if saved.get("result") is not None:
                return saved["result"]
            if saved.get("failure"):
                failure = saved["failure"]
                if failure.startswith("MODEL_TRANSPORT_ERROR:"):
                    raise ModelTransportError(failure)
                raise ValueError(failure)
            audit = saved.get("audit", [])
            if audit and audit[-1].get("parsed_response") is not None:
                parsed = audit[-1]["parsed_response"]
                if redact(parsed) == parsed:
                    save(path, redact(dict(operation=operation, scope=scope, audit=audit, result=parsed)))
                    return parsed
            def audit_receipt():
                clean = redact(audit)
                if audit[-1].get("parsed_response") != clean[-1].get("parsed_response"):
                    clean[-1]["parsed_response"] = None
                save(path, dict(operation=operation, scope=scope, audit=clean))

            def before_request():
                if self.usage()[0] >= self.maximum:
                    raise ModelBudget("Model call budget exhausted")

            try:
                result = ask_evolver(prompt, context, endpoint=self.endpoint, role=role, audit=audit,
                                     validate=validator, on_audit=audit_receipt, before_request=before_request,
                                     timeout=self.timeout, transport_retries=self.retries, resume_attempts=True)
            except ValueError as error:
                reason = str(error) if isinstance(error, ModelTransportError) else f"JSON_SCHEMA_ERROR: {error}"
                save(path, redact(dict(operation=operation, scope=scope, audit=audit, failure=reason)))
                raise
            save(path, redact(dict(operation=operation, scope=scope, audit=audit, result=result)))
            return result
        return invoke
