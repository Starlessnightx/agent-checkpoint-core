"""Compact status for the sequential Science checkpoint queue."""
import json
from pathlib import Path

from minisweagent.mini_checkpoint.repository import Repository

root = Path(__file__).resolve().parents[1] / 'benchmark_runs/science20-gpt61-high/queue'
manifest = json.loads((root / 'manifest.json').read_text())
print('queue:', manifest['status'], 'finished:', sum(t['status'] in {'completed','failed'} for t in manifest['tasks']), '/20')
for task in manifest['tasks']:
    if task['status'] == 'pending':
        continue
    info = {'index': task['index'], 'task': task['task'], 'status': task['status']}
    if task.get('evaluation'):
        info['rewards'] = task['evaluation']['score']['rewards']
        info['error_type'] = task['evaluation']['score']['error_type']
    if task['status'] == 'running':
        trial = Path(task['trial'])
        path = trial / 'agent/checkpoint-work/checkpoint-result.json'
        if path.exists():
            data = json.loads(path.read_text())
            if data.get('run_id'):
                repo = Repository(root / 'store')
                run = repo.get_run(data['run_id'])
                info['run_id'] = run['id']
                info['run_status'] = run['status']
                info['events'] = run['event_count']
                if run.get('branch_id'):
                    head = repo.get_branch(run['branch_id'])['head_checkpoint_id']
                    if head:
                        info['saved_calls'] = repo.get_checkpoint(head)['model_call_count']
        else:
            info['phase'] = 'environment/setup'
    print(json.dumps(info, ensure_ascii=False))
