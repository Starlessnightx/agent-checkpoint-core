"""New-process science continuation from a source-off joined checkpoint."""
import copy
import getpass
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from minisweagent.mini_checkpoint import Coordinator, Store
from minisweagent.mini_checkpoint.agent_adapter import revision
from minisweagent.mini_checkpoint.cli import make_model
from minisweagent.mini_checkpoint.environment import DockerIO
from minisweagent.mini_checkpoint.storage import locked, read_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'benchmark_runs/joined-science'
SOURCE = '66a4b1d2c6b7ea91eeafb1fb1a6c7d3ee946ac96c0be93e0eeba0d5c08f5a35b'
if subprocess.run(['docker', 'inspect', SOURCE], capture_output=True).returncode == 0:
    raise RuntimeError('Source container must be removed before this process restores')
os.environ['MODEL_API_KEY'] = getpass.getpass('Modelflare API key: ')
store = Store(OUT / 'store')
checkpoint = read_json(store.root / 'branches/continued.json')['head_checkpoint_id']
store.verify(checkpoint)
state = store.chain(checkpoint)[-1]['agent_state']
model = make_model(dict(state['model_state']['config']), state['model_state']['type'])
candidate = copy.deepcopy(state['config'])
candidate['environment']['timeout'] = 600
intervention = {'reason': 'defer nonquiescent snapshots without aborting task; increase command timeout explicitly', 'changes': {'config': {'before': state['config'], 'after': candidate}, 'revision': {'before': state['revision'], 'after': revision()}}}
(OUT / 'intervention.json').write_text(json.dumps(intervention, indent=2))
with locked(store.root):
    store.branch('recovered-timeout', checkpoint, intervention)
coordinator = Coordinator(store, 'recovered-timeout')
start = time.time()
agent = coordinator.restore_agent(checkpoint, model, intervention=intervention, environment_overrides={'timeout': 600})
restore_seconds = time.time() - start
try:
    result = agent.continue_run()
    artifacts = OUT / 'artifacts'
    artifacts.mkdir()
    subprocess.run(['docker', 'cp', agent.env.container_id + ':/app/.', str(artifacts)], check=True)
    store.verify(coordinator.parent)
    nodes = store.chain(coordinator.parent)
    report = {'source_checkpoint': checkpoint, 'source_container_id': SOURCE, 'source_container_removed_before_restore': True,
              'restore_seconds': restore_seconds, 'restored_initial_calls': state['n_calls'],
              'initial_history_preserved': agent.messages[:len(state['messages'])] == state['messages'],
              'intervention_file': str(OUT / 'intervention.json'), 'deferred_captures': [e for e in coordinator.events if 'deferred' in e], 'exit': result, 'final_calls': agent.n_calls, 'head': coordinator.parent,
              'checkpoint_count': len(nodes), 'pack_bytes': sum(p.stat().st_size for p in (store.root / 'packs').glob('*.pack')),
              'capture_seconds': [n['capture_seconds'] for n in nodes],
              'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
              'continuation_seconds': time.time() - start, 'checkpoint_integrity': True, 'full_verifier_run': False}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
finally:
    DockerIO(agent.env).close()
