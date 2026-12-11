"""Generate a small Harbor task split and an independently configured Executor."""

import argparse
from pathlib import Path
from urllib.parse import urlsplit

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executor-url", required=True)
    parser.add_argument("--executor-model", required=True)
    args = parser.parse_args()
    url = urlsplit(args.executor_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
        parser.error("--executor-url must be an HTTP(S) URL without embedded credentials")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    template = Path(__file__).with_name("search.yaml")
    search = yaml.safe_load(template.read_text())
    search["initial_harness"]["source"] = str(template.resolve().parents[2])
    (output / "search.yaml").write_text(yaml.safe_dump(search))
    executor = {
        "agent": {"system_template": "Use bash to solve the task.", "instance_template": "{{ task }}", "step_limit": 12},
        "model": {"model_class": "minisweagent.mini_checkpoint.model.HTTPChatModel", "model_name": args.executor_model,
                  "cost_tracking": "ignore_errors",
                  "model_kwargs": {"api_base": args.executor_url, "api_key_env": "EXECUTOR_API_KEY"}},
        "environment": {"image": "python:3.11-slim", "cwd": "/app",
                        "run_args": ["--rm", "--cpus=1", "--memory=4g", "--network=none"]},
    }
    (output / "executor.yaml").write_text(yaml.safe_dump(executor))
    manifest = {}
    for split, names in {"exploration": ("alpha", "beta"), "validation": ("dev",), "holdout": ("test",)}.items():
        manifest[split] = []
        for name in names:
            task = output / "tasks" / name
            (task / "environment").mkdir(parents=True)
            (task / "tests").mkdir()
            (task / "instruction.md").write_text(f"Write exactly {name} to /app/result, then submit.")
            (task / "environment/Dockerfile").write_text("FROM python:3.11-slim\nWORKDIR /app\n")
            (task / "tests/Dockerfile").write_text("FROM python:3.11-slim\nCOPY . /tests/\n")
            (task / "task.toml").write_text(
                'version = "1.0"\nartifacts = ["/app/"]\n[agent]\ntimeout_sec = 300\n'
                '[environment]\ncpus = 1\nmemory_mb = 4096\nnetwork_mode = "no-network"\n'
                '[verifier]\nenvironment_mode = "separate"\ntimeout_sec = 60\n'
                '[verifier.environment]\nnetwork_mode = "no-network"\n'
            )
            (task / "tests/test.sh").write_text(
                '#!/bin/bash\nmkdir -p /logs/verifier\n'
                f'if [ "$(cat /app/result)" = {name} ]; then reward=1; else reward=0; fi\n'
                'printf "%s\\n" "$reward" > /logs/verifier/reward.txt\n'
            )
            manifest[split].append({"task_id": name, "task": str(task.relative_to(output))})
    (output / "tasks.yaml").write_text(yaml.safe_dump(manifest))


if __name__ == "__main__":
    main()
