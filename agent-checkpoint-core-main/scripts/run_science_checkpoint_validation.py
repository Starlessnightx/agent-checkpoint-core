"""Complete source-off Science validation with retained trajectories and the original verifier."""
import argparse
import getpass
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TASK = Path(os.environ.get("SCIENCE_TASK_ROOT", ROOT / "benchmark_runs/automation/science-0.1-tasks")).expanduser() / "dna-storage-codec"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--stop-after', type=int, default=5)
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
settings = yaml.safe_load((ROOT / 'benchmark_runs/joined-science/config.yaml').read_text())
settings['environment']['timeout'] = 600
settings['model']['model_kwargs']['timeout'] = 300
(out / 'config.yaml').write_text(yaml.safe_dump(settings, sort_keys=False))
key = getpass.getpass('Modelflare API key: ')
child_env = os.environ | {'MODEL_API_KEY': key, 'PYTHONPATH': str(ROOT / 'src'), 'MSWEA_GLOBAL_CONFIG_DIR': '/private/tmp/mini-config'}
del key
command = [sys.executable, '-m', 'minisweagent.mini_checkpoint.cli']
report = {'task': str(TASK), 'model': settings['model']['model_name'], 'platform': settings['model']['model_kwargs']['api_base'], 'status': 'running', 'started_at': time.time()}


def record():
    (out / 'report.json').write_text(json.dumps(report, indent=2))


def stage(name, argv, timeout=None):
    print('STAGE=' + name, flush=True)
    started = time.time()
    with (out / (name + '.log')).open('w') as log:
        process = subprocess.Popen(argv, cwd=ROOT, env=child_env, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    report[name + '_seconds'] = time.time() - started
    record()
    if code:
        raise RuntimeError(f'{name} failed with exit code {code}; inspect {name}.log')


record()
try:
    stage('source', [*command, 'run', '--task', str(TASK / 'instruction.md'), '--config', str(out / 'config.yaml'), '--store', str(out / 'store'), '--branch', 'baseline', '--stop-after', str(args.stop_after)])
    source_log = (out / 'source.log').read_text()
    source_containers = re.findall(r'Started container .*? with ID\s+([0-9a-f]{64})', source_log, re.S)
    if not source_containers:
        raise RuntimeError('Source container identity was not recorded')
    assert all(subprocess.run(['docker', 'inspect', cid], capture_output=True).returncode != 0 for cid in source_containers)
    from minisweagent.mini_checkpoint import Store
    from minisweagent.mini_checkpoint.storage import read_json
    store = Store(out / 'store')
    head = read_json(store.root / 'branches/baseline.json')['head_checkpoint_id']
    nodes = store.chain(head)
    checkpoint = next(n['checkpoint_id'] for n in reversed(nodes) if n['boundary'] == 'after_step')
    state = store.chain(checkpoint)[-1]['agent_state']
    source_path = store.root / 'runs' / (store.chain(checkpoint)[-1]['run_id'] + '.traj.json')
    shutil.copy2(source_path, out / 'source.traj.json')
    report.update(source_checkpoint=checkpoint, saved_calls=state['n_calls'], source_containers=source_containers, source_containers_removed=True)
    record()
    stage('resume', [*command, 'resume', '--store', str(store.root), '--checkpoint', checkpoint, '--new-branch', 'continued', '--artifacts', str(out / 'artifacts')])
    final_head = read_json(store.root / 'branches/continued.json')['head_checkpoint_id']
    store.verify(final_head)
    terminal = store.chain(final_head)[-1]
    trajectory_path = store.root / 'runs' / (terminal['run_id'] + '.traj.json')
    trajectory = json.loads(trajectory_path.read_text())
    assert trajectory['messages'][:len(state['messages'])] == state['messages']
    assert trajectory['messages'] == terminal['agent_state']['messages']
    assert trajectory['info']['model_stats']['api_calls'] == terminal['agent_state']['n_calls']
    (out / 'full.traj.json').write_text(json.dumps(trajectory, indent=2, ensure_ascii=False))
    with (out / 'events.jsonl').open('w') as stream:
        for number, message in enumerate(trajectory['messages']):
            stream.write(json.dumps({'sequence': number, 'message': message}, ensure_ascii=False) + '\n')
    report.update(head=final_head, exit_status=trajectory['info']['exit_status'], final_calls=terminal['agent_state']['n_calls'], message_count=len(trajectory['messages']), history_prefix_preserved=True, full_trajectory_matches_terminal_checkpoint=True, full_trajectory=str(out / 'full.traj.json'), checkpoints=len(store.chain(final_head)), checkpoint_integrity=True, packed_bytes=sum(p.stat().st_size for p in (store.root / 'packs').glob('*.pack')))
    record()
    stage('verifier-build', ['docker', 'build', '-t', 'mini-science-dna-verifier:local', str(TASK / 'tests')], timeout=600)
    shutil.copytree(out / 'artifacts', out / 'verifier-app')
    (out / 'verifier').mkdir()
    stage('verifier', ['docker', 'run', '--rm', '--network=none', '--cpus=1', '--memory=4g', '-v', str(out / 'verifier-app') + ':/app', '-v', str(out / 'verifier') + ':/logs/verifier', 'mini-science-dna-verifier:local', 'bash', '/tests/test.sh'], timeout=420)
    report['reward'] = (out / 'verifier/reward.txt').read_text().strip()
    report['verifier_summary'] = json.loads((out / 'verifier/ctrf.json').read_text())['results']['summary']
    all_text = [p for p in out.rglob('*') if p.is_file() and p.suffix in ('.json', '.jsonl', '.log', '.yaml')]
    assert all(child_env['MODEL_API_KEY'].encode() not in p.read_bytes() for p in all_text)
    report.update(status='complete', elapsed_seconds=time.time() - report['started_at'], credential_scan_passed=True, trajectory_sha256=hashlib.sha256((out / 'full.traj.json').read_bytes()).hexdigest())
    record()
    print(json.dumps(report, indent=2), flush=True)
except BaseException as error:
    report.update(status='failed', error_type=type(error).__name__, error=str(error))
    record()
    raise
