"""Check full trace continuity and restore a nonempty real checkpoint without sampling."""
import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from minisweagent.mini_checkpoint import Coordinator, Store
from minisweagent.mini_checkpoint.agent_adapter import revision
from minisweagent.mini_checkpoint.cli import make_model
from minisweagent.mini_checkpoint.environment import DockerIO
from minisweagent.mini_checkpoint.storage import locked
from minisweagent.models import GLOBAL_MODEL_STATS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-dir', type=Path, required=True)
args = parser.parse_args()
root = args.run_dir.resolve()
report = json.loads((root / 'report.json').read_text())
assert report['status'] == 'complete'
trajectory = json.loads((root / 'full.traj.json').read_text())
source = json.loads((root / 'source.traj.json').read_text())
events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
assert source['messages'] == trajectory['messages'][:len(source['messages'])]
assert [e['sequence'] for e in events] == list(range(len(trajectory['messages'])))
assert [e['message'] for e in events] == trajectory['messages']
assert hashlib.sha256((root / 'full.traj.json').read_bytes()).hexdigest() == report['trajectory_sha256']
store = Store(root / 'store')
store.verify(report['head'])
node = next(n for n in store.chain(report['head']) if n['boundary'] == 'after_step' and n['agent_state']['n_calls'] > report['saved_calls'] and any(name.startswith('app/') and r.get('ref') and r.get('size', 0) > 0 for name, r in n['environment'].items()))
current_revision = revision()
intervention = None
if node['agent_state']['revision'] != current_revision:
    intervention = {'reason': 'fix directory metadata and hardlink restoration after in-place changes', 'changes': {'revision': {'before': node['agent_state']['revision'], 'after': current_revision}}}
    (root / 'restore-fix-intervention.json').write_text(json.dumps(intervention, indent=2))
branch = 'task-files-' + node['checkpoint_id'][:8] + '-' + current_revision['adapter_sha256'][:8]
with locked(store.root):
    store.branch(branch, node['checkpoint_id'], intervention)
coordinator = Coordinator(store, branch)
model = make_model(dict(node['agent_state']['model_state']['config']), node['agent_state']['model_state']['type'])
before = GLOBAL_MODEL_STATS.n_calls
started = time.time()
agent = coordinator.restore_agent(node['checkpoint_id'], model, intervention=intervention)
cid = agent.env.container_id
try:
    assert agent.messages == node['agent_state']['messages']
    assert agent.n_calls == node['agent_state']['n_calls']
    assert agent.cost == node['agent_state']['cost']
    assert GLOBAL_MODEL_STATS.n_calls == before
    if 'nonempty_checkpoint_restore' in report:
        report.setdefault('other_restore_checks', []).append(report['nonempty_checkpoint_restore'])
    report['nonempty_checkpoint_restore'] = {'checkpoint': node['checkpoint_id'], 'calls': agent.n_calls, 'modified_nonempty_files': sum(bool(r.get('ref')) and r.get('size', 0) > 0 for r in node['environment'].values()), 'task_nonempty_files': sum(name.startswith('app/') and bool(r.get('ref')) and r.get('size', 0) > 0 for name, r in node['environment'].items()), 'new_container_id': cid, 'restore_seconds': time.time() - started, 'files_verified': True, 'history_and_counters_verified': True, 'same_revision': intervention is None, 'explicit_revision_intervention': str(root / 'restore-fix-intervention.json') if intervention else None, 'new_model_queries': 0}
finally:
    DockerIO(agent.env).close()
containers = []
for name in ('source', 'resume'):
    containers.extend(re.findall(r'Started container .*? with ID\s+([0-9a-f]{64})', (root / (name + '.log')).read_text(), re.S))
containers.append(cid)
remaining = [c for c in containers if subprocess.run(['docker', 'inspect', c], capture_output=True).returncode == 0]
assert not remaining
report.update(trajectory_continuity_verified=True, events_count=len(events), all_owned_containers_removed=True, verified_container_ids=containers)
(root / 'report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
