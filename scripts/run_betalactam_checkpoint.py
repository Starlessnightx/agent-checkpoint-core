"""Run the original betalactam task with a process-scoped Docker proxy override."""
import asyncio
import argparse
import getpass
import json
import os
import tempfile
from pathlib import Path

from minisweagent.mini_checkpoint.harbor_runner import run_trial

ROOT = Path(__file__).resolve().parents[1]
TASK = Path(os.environ.get("SCIENCE_TASK_ROOT", ROOT / "benchmark_runs/automation/science-0.1-tasks")).expanduser() / "betalactam-multimodal-transfer"
OUT = ROOT / 'benchmark_runs/betalactam-20261118'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--trial-name', default='trial-direct')
    args = parser.parse_args()
    os.environ['MODEL_API_KEY'] = getpass.getpass('Modelflare API key: ')
    original = Path.home() / '.docker'
    with tempfile.TemporaryDirectory(prefix='mini-betalactam-docker-') as temporary:
        scoped = Path(temporary)
        config = json.loads((original / 'config.json').read_text())
        config.pop('proxies', None)
        (scoped / 'config.json').write_text(json.dumps(config))
        (scoped / 'config.json').chmod(0o600)
        (scoped / 'contexts').symlink_to(original / 'contexts', target_is_directory=True)
        if (original / 'cli-plugins').exists():
            (scoped / 'cli-plugins').symlink_to(original / 'cli-plugins', target_is_directory=True)
        os.environ['DOCKER_CONFIG'] = str(scoped)
        report = asyncio.run(run_trial(task=TASK, store=OUT / 'store', config=OUT / 'config.yaml', output=OUT / args.trial_name))
        print(json.dumps(report, indent=2), flush=True)
