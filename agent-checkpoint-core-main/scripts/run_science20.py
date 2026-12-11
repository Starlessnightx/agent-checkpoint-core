"""Sequential, journaled Harbor checkpoint trials with a process-local Docker config."""
import argparse
import base64
import getpass
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile
import zlib
from pathlib import Path

import requests
import yaml

from minisweagent.mini_checkpoint.agent_adapter import revision
from minisweagent.mini_checkpoint.harbor_artifacts import artifact_paths
from minisweagent.mini_checkpoint.storage import atomic_json
from minisweagent.models.utils.actions_toolcall import BASH_TOOL

ROOT = Path(__file__).resolve().parents[1]
TASKS = 'eeg-erp-recovery geometric-pharmacophore-alignment ankle-mri-findings diag-chipseq dna-storage-codec cilia-segmentation duan-thesis dapi-he-alignment baseline-free-localization ambient-rna-correction amr-poisson-optimize betalactam-multimodal-transfer cell-lineage-reconstruction energy-routing 3x2pt-inference mendota-ice-phenology certified-sparse-regression xrd-multiphase-qpa ont-tn-qc clinical-metadata-recovery'.split()
TASK_ROOT = Path(os.environ.get("SCIENCE_TASK_ROOT", ROOT / "benchmark_runs/automation/science-0.1-tasks")).expanduser()


def prepare(output: Path, platform: str) -> dict:
    if (output / 'manifest.json').exists():
        manifest = json.loads((output / 'manifest.json').read_text())
        if manifest['revision'] != revision():
            raise ValueError('Implementation changed; use a new batch output directory')
        if manifest.get('platform') != platform:
            raise ValueError('Platform changed; use a new batch output directory')
        return manifest
    output.mkdir(parents=True, exist_ok=True)
    (output / 'configs').mkdir()
    (output / 'trials').mkdir()
    (output / 'logs').mkdir()
    template = yaml.safe_load((ROOT / 'benchmark_runs/science20-gpt61-high/agent-model-template.yaml').read_text())
    template['model']['tool_images_as_user'] = True
    template['model']['multimodal_regex'] = r'(?s)<MSWEA_MULTIMODAL_CONTENT>\s*<CONTENT_TYPE>(image_url)</CONTENT_TYPE>\s*(data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+)\s*</MSWEA_MULTIMODAL_CONTENT>'
    template['agent']['system_template'] += '\nTo inspect an image, print an XML-style block named MSWEA_MULTIMODAL_CONTENT, with a CONTENT_TYPE child containing image_url, followed by the actual data URL, then close the outer block. Resize large images before encoding. Do not emit placeholder image data. Follow task restrictions on writable paths.'
    entries = []
    for index, name in enumerate(TASKS, 1):
        task = TASK_ROOT / name
        definition = tomllib.loads((task / 'task.toml').read_text())
        artifacts = artifact_paths(definition['artifacts'])
        env = definition['environment']
        settings = json.loads(json.dumps(template))
        settings['agent']['wall_time_limit_seconds'] = int(definition['agent']['timeout_sec'])
        settings['environment'] = {'timeout': 1200, 'container_timeout': '9h', 'run_args': ['--rm', f"--cpus={env['cpus']}", f"--memory={env['memory_mb']}m"]}
        policy = definition.get('agent', {}).get('network_mode') or env.get('network_mode', 'public')
        if policy == 'no-network':
            settings['environment']['run_args'].append('--network=none')
        elif policy != 'public':
            raise ValueError('Unsupported network policy: ' + name)
        config = output / 'configs' / f'{index:02d}-{name}.yaml'
        config.write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True))
        entries.append({'index': index, 'task': name, 'path': str(task), 'config': str(config),
                        'config_sha256':hashlib.sha256(config.read_bytes()).hexdigest(),
                        'trial': str(output / 'trials' / f'{index:02d}-{name}'), 'status': 'pending', 'artifacts': artifacts})
    manifest = {'model': 'gpt-6.1-sol', 'reasoning_effort': 'high', 'created_at': time.time(),
                'revision': revision(), 'platform': platform, 'order': TASKS, 'tasks': entries, 'status': 'prepared'}
    atomic_json(output / 'manifest.json', manifest)
    with zipfile.ZipFile(output / 'harness-source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for source in sorted((ROOT / 'src').rglob('*.py')):
            archive.write(source, source.relative_to(ROOT))
        archive.write(Path(__file__), 'scripts/run_science20.py')
    return manifest


def healthcheck(key: str, output: Path) -> None:
    from minisweagent.mini_checkpoint.cli import make_model
    settings = yaml.safe_load(Path(json.loads((output/'manifest.json').read_text())['tasks'][0]['config']).read_text())
    system = make_model(dict(settings['model'])).format_message(role='system',content=settings['agent']['system_template'])
    if any(item['type'] != 'text' for item in system['content']):
        raise ValueError('System instruction unexpectedly expanded into multimodal data')
    def chunk(kind, value):
        return struct.pack('!I', len(value)) + kind + value + struct.pack('!I', zlib.crc32(kind + value) & 0xffffffff)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', 32, 32, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress((b'\0'+b'\xff\xff\xff'*32)*32)) + chunk(b'IEND', b'')
    response = requests.post('https://modelflare.dev/v1/chat/completions',
        headers={'Authorization': 'Bearer ' + key}, timeout=300,
        json={'model': 'gpt-6.1-sol', 'reasoning_effort': 'high', 'max_tokens': 1024,
              'messages': [system, {'role':'user','content':[{'type':'text','text':'Health check. Call bash with command true.'},
                  {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(png).decode()}}]}],
              'tools':[BASH_TOOL], 'tool_choice':{'type':'function','function':{'name':'bash'}}})
    response.raise_for_status()
    result = response.json()
    if not result.get('choices', [{}])[0].get('message', {}).get('tool_calls'):
        raise ValueError('Model health check did not produce a tool call')
    atomic_json(output / 'model-health.json', {'requested_model':'gpt-6.1-sol','reasoning_effort':'high',
        'returned_model':result.get('model'),'image_request_accepted':True,'tool_call_returned':True,'usage':result.get('usage')})


def execute(output: Path, manifest: dict) -> None:
    os.environ['MODEL_API_KEY'] = getpass.getpass('Modelflare API key: ')
    healthcheck(os.environ['MODEL_API_KEY'], output)
    original = Path.home() / '.docker'
    with tempfile.TemporaryDirectory(prefix='mini-science20-docker-') as temporary:
        scoped = Path(temporary)
        config = json.loads((original / 'config.json').read_text())
        config.pop('proxies', None)
        (scoped / 'config.json').write_text(json.dumps(config))
        (scoped / 'config.json').chmod(0o600)
        for directory in ('contexts','cli-plugins'):
            if (original / directory).exists():
                (scoped / directory).symlink_to(original / directory, target_is_directory=True)
        child_env = os.environ | {'DOCKER_CONFIG':str(scoped),'PYTHONPATH':str(ROOT/'src'), 'MSWEA_GLOBAL_CONFIG_DIR':'/private/tmp/mini-config', 'DOCKER_DEFAULT_PLATFORM':manifest['platform']}
        manifest['status'] = 'running'
        for entry in manifest['tasks']:
            if entry['status'] in {'completed','failed'}:
                continue
            if entry['status'] == 'running' or Path(entry['trial']).exists():
                raise ValueError('Previous attempt needs inspection before restarting: ' + entry['task'])
            if revision() != manifest['revision']:
                raise ValueError('Implementation changed during the batch')
            if hashlib.sha256(Path(entry['config']).read_bytes()).hexdigest() != entry['config_sha256']:
                raise ValueError('Task configuration changed: ' + entry['task'])
            entry.update(status='running', started_at=time.time())
            atomic_json(output/'manifest.json',manifest)
            command = [sys.executable,'-m','minisweagent.mini_checkpoint.cli','tree','harbor',
                '--task',entry['path'],'--config',entry['config'],'--store',str(output/'store'),'--output',entry['trial']]
            with (output/'logs'/f"{entry['index']:02d}-{entry['task']}.log").open('w') as log:
                process = subprocess.Popen(command,cwd=ROOT,env=child_env,stdout=log,stderr=subprocess.STDOUT)
                entry['pid'] = process.pid
                atomic_json(output/'manifest.json',manifest)
                code = process.wait()
            report = Path(entry['trial'])/'checkpoint-evaluation.json'
            entry.update(status='completed' if code==0 else 'failed',finished_at=time.time(),returncode=code)
            if report.exists():
                entry['evaluation'] = json.loads(report.read_text())
            atomic_json(output/'manifest.json',manifest)
            print(f"{entry['index']:02d}/20 {entry['task']}: {entry['status']}",flush=True)
        manifest.update(status='completed',finished_at=time.time())
        atomic_json(output/'manifest.json',manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'benchmark_runs/science20-gpt61-high/queue')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--platform',choices=['linux/amd64','linux/arm64'],default='linux/amd64')
    args = parser.parse_args()
    output = args.output.resolve()
    manifest = prepare(output,args.platform)
    if not args.prepare_only:
        lock = output / 'runner.lock'
        lock.mkdir()
        atomic_json(lock/'owner.json', {'pid':os.getpid(),'started_at':time.time()})
        try:
            execute(output,manifest)
        finally:
            (lock/'owner.json').unlink()
            lock.rmdir()
