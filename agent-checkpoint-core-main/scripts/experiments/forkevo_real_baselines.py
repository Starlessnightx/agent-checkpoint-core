"""Collect real Science baseline trajectories for the ForkEvo study."""
import json
import os
import tempfile
import tomllib
from pathlib import Path

import yaml

from minisweagent.mini_checkpoint.harbor_runner import run, directory_digest
from minisweagent.mini_checkpoint.storage import atomic_json

ROOT = Path(__file__).resolve().parents[2]
TASKS = Path(os.environ.get("SCIENCE_TASK_ROOT", ROOT / "benchmark_runs/automation/science-0.1-tasks")).expanduser()
OUT = ROOT / 'benchmark_runs/forkevo-real-study'
SPLITS = {
    'development': ['mendota-ice-phenology', 'symbolic-regression', 'masked-spherical-remap',
                    'certified-sparse-regression', 'variable-star-vetting', 'xrd-multiphase-qpa'],
    'heldout': ['finite-free-stam', 'energy-routing', 'rv-astrometry-fitting',
                'cmb-cross-inference', 'guided-wave-localization', 'nanoindentation-property-extraction'],
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = yaml.safe_load((ROOT/'benchmark_runs/science20-gpt61-high/agent-model-template.yaml').read_text())
    tasks = {}
    for split, names in SPLITS.items():
        for name in names:
            task = TASKS/name
            definition = tomllib.loads((task/'task.toml').read_text())
            env = definition['environment']
            args = ['--rm', f"--cpus={env['cpus']}", f"--memory={env['memory_mb']}m"]
            if definition.get('agent', {}).get('network_mode', env.get('network_mode')) == 'no-network':
                args.append('--network=none')
            cfg = baseline | {'agent': baseline['agent'] | {'step_limit': 40},
                              'environment': {'run_args': args, 'timeout': 600, 'container_timeout': '9h'}}
            cfg_path = OUT/f'{name}.yaml'
            cfg_path.write_text(yaml.safe_dump(cfg))
            tasks[name] = {'split':split, 'config':str(cfg_path), 'path':str(task),
                           'digest':directory_digest(task, ('instruction.md','task.toml','environment','tests'))}
    atomic_json(OUT/'cohort.json',tasks)
    original = Path.home()/'.docker'
    with tempfile.TemporaryDirectory(prefix='forkevo-study-docker-') as temp:
        local = Path(temp)
        config = json.loads((original/'config.json').read_text())
        config.pop('proxies', None)
        (local/'config.json').write_text(json.dumps(config))
        for name in ('cli-plugins','contexts'):
            if (original/name).exists():
                (local/name).symlink_to(original/name)
        os.environ.update(DOCKER_CONFIG=temp, DOCKER_DEFAULT_PLATFORM='linux/amd64')
        status = {}
        for name, entry in tasks.items():
            output = OUT/'baseline'/name
            result = output/'checkpoint-evaluation.json'
            if result.exists():
                status[name] = json.loads(result.read_text())
            else:
                try:
                    status[name] = run(task=Path(entry['path']), store=OUT/'store', output=output,
                                       config=Path(entry['config']), every=2)
                except (ValueError, RuntimeError, OSError) as error:
                    status[name] = {'error_type':type(error).__name__, 'message':str(error)}
            atomic_json(OUT/'baseline-status.json', status)


if __name__ == '__main__':
    main()
