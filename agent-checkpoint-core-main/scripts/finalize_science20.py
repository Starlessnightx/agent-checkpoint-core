"""Collect queue results and regrade submitted checkpoints after verifier infrastructure failures."""
import asyncio
import json
import os
import tempfile
from pathlib import Path

from minisweagent.mini_checkpoint.harbor_runner import run_trial
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import atomic_json

ROOT = Path(__file__).resolve().parents[1] / 'benchmark_runs/science20-gpt61-high/queue'


async def finish() -> None:
    manifest = json.loads((ROOT/'manifest.json').read_text())
    if manifest['status'] != 'completed':
        raise ValueError('Wait for all sequential task attempts to finish')
    repo = Repository(ROOT/'store',quota=32*1024**3)
    results = []
    for entry in manifest['tasks']:
        evaluation = entry.get('evaluation', {})
        trial = Path(entry['trial'])
        native_path = trial/'agent/checkpoint-result.json'
        native = json.loads(native_path.read_text()) if native_path.exists() else {}
        checkpoint = native.get('checkpoint_id')
        sealed_terminal = checkpoint and repo.get_checkpoint(checkpoint)['resume_phase'] == 'terminal'
        if evaluation.get('score',{}).get('rewards') is None and native.get('outcome',{}).get('exit_status') == 'Submitted' and sealed_terminal:
            target = ROOT/'regrades'/f"{entry['index']:02d}-{entry['task']}"
            if not (target/'checkpoint-evaluation.json').exists():
                await run_trial(task=Path(entry['path']),store=ROOT/'store',output=target,checkpoint=checkpoint,verify_only=True)
            evaluation = json.loads((target/'checkpoint-evaluation.json').read_text())
        row = {'index':entry['index'],'task':entry['task'],'original_status':entry['status'],
               'evaluation':evaluation,'checkpoint_id':checkpoint,'run_id':native.get('run_id'),
               'exit_status':native.get('outcome',{}).get('exit_status')}
        if native.get('run_id'):
            run = repo.get_run(native['run_id'])
            row['metrics'] = run['metrics']
            row['task_id'] = run['task_id']
            row['trajectory'] = str(repo.root/'runs'/run['id']/'trajectory.json')
        if checkpoint:
            row['checkpoint_count'] = len(repo.ancestors(checkpoint))
            row['integrity_verified'] = repo.resolve_restore_plan(checkpoint,verify=True)['verified']
        results.append(row)
        atomic_json(ROOT/'results.json',{'model':manifest['model'],'reasoning_effort':'high','platform':manifest['platform'],'tasks':results,'finished':len(results)==20})
    print('Final results saved:',ROOT/'results.json')


if __name__ == '__main__':
    original = Path.home()/'.docker'
    with tempfile.TemporaryDirectory(prefix='mini-science20-regrade-') as temporary:
        scoped = Path(temporary)
        config = json.loads((original/'config.json').read_text())
        config.pop('proxies',None)
        (scoped/'config.json').write_text(json.dumps(config))
        (scoped/'config.json').chmod(0o600)
        for name in ('contexts','cli-plugins'):
            if (original/name).exists():(scoped/name).symlink_to(original/name,target_is_directory=True)
        os.environ['DOCKER_CONFIG']=str(scoped)
        os.environ['DOCKER_DEFAULT_PLATFORM']='linux/amd64'
        asyncio.run(finish())
