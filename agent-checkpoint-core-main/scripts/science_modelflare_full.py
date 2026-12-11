"""Run a real Science task for a bounded number of steps and resume its state."""
import getpass
import json
import os
import subprocess
import hashlib
import time
from pathlib import Path

import requests
import litellm
import yaml


from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'benchmark_runs' / ('science-modelflare-full-' + str(__import__('time').time_ns()))
OUT.mkdir(parents=True)
TASK = Path(os.environ.get("SCIENCE_TASK_ROOT", ROOT / "benchmark_runs/automation/science-0.1-tasks")).expanduser() / "dna-storage-codec"
api_key = getpass.getpass('Modelflare API key: ')
config = yaml.safe_load((ROOT / 'src/minisweagent/config/mini.yaml').read_text())['agent']
config.update(checkpoint_dir=OUT / 'checkpoints', output_path=OUT / 'agent.traj.json', step_limit=0, cost_limit=0, wall_time_limit_seconds=28800)
class ScienceModel(LitellmModel):
    def _query(self, messages, **kwargs):
        response = requests.post('https://modelflare.dev/v1/chat/completions', headers={'Authorization': 'Bearer ' + api_key}, json={'model': 'gpt-5.6-sol', 'messages': messages, 'tools': [BASH_TOOL], 'max_tokens': 12000}, timeout=180)
        if not response.ok:
            raise RuntimeError(f'Modelflare HTTP {response.status_code}')
        return litellm.ModelResponse(**response.json())


model = ScienceModel(model_name='openai/gpt-5.6-sol', cost_tracking='ignore_errors')
env = DockerEnvironment(image='harness-task-dna-storage-codec-1794815540402157000:latest', cwd='/app', timeout=120, container_timeout='9h', run_args=['--rm', '--cpus=1', '--memory=4g'])
print(f'RUN_DIRECTORY={OUT}', flush=True)
started = time.time()
try:
    agent = DefaultAgent(model, env, **config)
    result = agent.run((TASK / 'instruction.md').read_text())
    artifacts = OUT / 'artifacts'
    artifacts.mkdir()
    subprocess.run(['docker', 'cp', env.container_id + ':/app/.', str(artifacts)], check=True)
    print('Agent finished; starting separate verifier', flush=True)
    build = subprocess.run(['docker', 'build', '-t', 'mini-science-dna-verifier:local', str(TASK / 'tests')], capture_output=True, text=True)
    (OUT / 'verifier-build.log').write_text(build.stdout + build.stderr)
    build.check_returncode()
    logs = OUT / 'verifier'
    logs.mkdir()
    verifier = subprocess.run(['docker', 'run', '--rm', '--network=none', '--cpus=1', '--memory=4g', '-v', str(artifacts) + ':/app', '-v', str(logs) + ':/logs/verifier', 'mini-science-dna-verifier:local', 'bash', '/tests/test.sh'], capture_output=True, text=True, timeout=420)
    (OUT / 'verifier.log').write_text(verifier.stdout + verifier.stderr)
    checkpoints = list((OUT / 'checkpoints').glob('*.json'))
    for p in checkpoints:
        d = json.loads(p.read_text())
        raw = json.dumps(d['state'], sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
        assert hashlib.sha256(raw).hexdigest() == d['sha256']
    report = {'task': str(TASK), 'model': 'gpt-5.6-sol', 'platform': 'https://modelflare.dev', 'exit': result, 'calls': agent.n_calls, 'elapsed_seconds': time.time() - started, 'checkpoint_count': len(checkpoints), 'checkpoint_integrity': True, 'verifier_returncode': verifier.returncode, 'reward': (logs / 'reward.txt').read_text().strip() if (logs / 'reward.txt').exists() else None, 'full_verifier_run': True}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
finally:
    env.cleanup()
