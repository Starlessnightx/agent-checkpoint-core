"""Export individual native viewer-compatible trajectories with checkpoint lineage."""
import json
from pathlib import Path

from minisweagent.mini_checkpoint.repository import Repository

ROOT = Path(__file__).resolve().parents[1] / 'benchmark_runs/science20-gpt61-high'


def export() -> None:
    manifest = json.loads((ROOT / 'queue/manifest.json').read_text())
    repo = Repository(ROOT / 'queue/store')
    output = ROOT / 'exports/task-trajectories'
    output.mkdir(exist_ok=True)
    for task in manifest['tasks'][1:4]:
        trial = Path(task['trial'])
        native = json.loads((trial / 'agent/checkpoint-result.json').read_text())
        run = repo.get_run(native['run_id'])
        data = json.loads((repo.root / 'runs' / run['id'] / 'trajectory.json').read_text())
        checkpoints = list(reversed(repo.ancestors(native['checkpoint_id'], limit=10000)))
        assert checkpoints[-1]['resume_phase'] == 'terminal'
        reward = task['evaluation']['score']['rewards']['reward']
        data.update(task=task['task'], reward=reward, evaluation=task['evaluation'],
                    checkpoint_info={'run': run, 'branch': repo.get_branch(run['branch_id']),
                                     'head_checkpoint_id': native['checkpoint_id'], 'checkpoints': checkpoints,
                                     'note': 'Checkpoint metadata and lineage only. Environment packs remain in the original checkpoint store.'})
        data['viewer_meta'] = {'id': run['id'], 'label': task['task'], 'reward': reward,
                               'model_calls': data['info']['model_stats']['api_calls'],
                               'inherited_calls': run['inherited_calls'], 'source_checkpoint': run['source_checkpoint_id'],
                               'run_seconds': run['metrics']['task_seconds'], 'financial_cost_known': True,
                               'checkpoint_count': len(checkpoints), 'head_checkpoint_id': native['checkpoint_id'],
                               'verifier_note': f"Harbor verifier reward={reward}; 检查点 {len(checkpoints)} 个；终点 {native['checkpoint_id']}"}
        call = 0
        for message in data['messages']:
            extra = message.get('extra', {})
            extra.pop('raw_output', None)
            if message.get('tool_calls'):
                extra.pop('actions', None)
            if message['role'] == 'assistant':
                call += 1
                matching = [cp for cp in checkpoints if cp['model_call_count'] == call]
                if matching:
                    extra['checkpoints'] = matching
        breakdown = trial / 'verifier/score_breakdown.json'
        if breakdown.exists():
            data['score_breakdown'] = json.loads(breakdown.read_text())
        target = output / f"{task['task']}.json"
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
        saved = json.loads(target.read_text())
        original = json.loads((repo.root / 'runs' / run['id'] / 'trajectory.json').read_text())
        assert len(saved['messages']) == len(original['messages'])
        for left, right in zip(saved['messages'], original['messages']):
            for key in ('content', 'tool_calls', 'tool_call_id', 'reasoning_content'):
                assert left.get(key) == right.get(key)
        print(target.name, target.stat().st_size, 'bytes;', len(checkpoints), 'checkpoints')


if __name__ == '__main__':
    export()
