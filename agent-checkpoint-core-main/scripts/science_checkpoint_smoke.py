"""Run a real Science task for a bounded number of steps and resume its state."""
import hashlib
import json
import time
import os
from pathlib import Path

import requests
import litellm
import yaml

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'benchmark_runs/science-checkpoint-smoke'
TASK = Path(os.environ.get("SCIENCE_TASK_ROOT", ROOT / "benchmark_runs/automation/science-0.1-tasks")).expanduser() / "dna-storage-codec"
api_key = os.environ['DEEPSEEK_API_KEY']
config = yaml.safe_load((ROOT / 'src/minisweagent/config/default.yaml').read_text())['agent']
config.update(checkpoint_dir=OUT / 'checkpoints', output_path=OUT / 'first.traj.json', step_limit=3, cost_limit=1, wall_time_limit_seconds=300)
class ScienceModel(LitellmTextbasedModel):
    def _query(self, messages, **kwargs):
        response = requests.post('https://api.deepseek.com/chat/completions', headers={'Authorization': 'Bearer ' + api_key}, json={'model': 'deepseek-chat', 'messages': messages, 'max_tokens': 3000}, timeout=90)
        response.raise_for_status()
        return litellm.ModelResponse(**response.json())


model = ScienceModel(model_name='openai/deepseek-chat', cost_tracking='ignore_errors', model_kwargs={'api_base': 'https://api.deepseek.com', 'timeout': 90, 'max_retries': 0})
env = DockerEnvironment(image='harness-task-dna-storage-codec-1794815540402157000:latest', cwd='/app')
try:
    agent = DefaultAgent(model, env, **config)
    first = agent.run((TASK / 'instruction.md').read_text())
    nodes = sorted((OUT / 'checkpoints').glob('*.json'))
    steps = [p for p in nodes if json.loads(p.read_text())['state']['boundary'] == 'step']
    if not steps:
        raise RuntimeError('No completed-step checkpoint produced')
    checkpoint = steps[-1]
    saved = json.loads(checkpoint.read_text())['state']
    config.update(step_limit=saved['n_calls'] + 1, output_path=OUT / 'resumed.traj.json')
    resumed = DefaultAgent(model, env, **config)
    result = resumed.run(resume=checkpoint)
    report = {'task': str(TASK), 'image': env.config.image, 'first_exit': first, 'resume_exit': result, 'checkpoint': str(checkpoint), 'saved_calls': saved['n_calls'], 'resumed_calls': resumed.n_calls, 'history_prefix_preserved': resumed.messages[:len(saved['messages'])] == saved['messages'], 'checkpoint_count': len(list((OUT / 'checkpoints').glob('*.json'))), 'task_artifacts': env.execute({'command': 'ls -la /app/encoder.py /app/decoder.py 2>/dev/null || true'}), 'full_verifier_run': False}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
finally:
    env.cleanup()
