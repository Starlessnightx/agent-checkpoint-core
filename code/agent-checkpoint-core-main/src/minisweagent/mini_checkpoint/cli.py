"""Explicit opt-in entry point for joined Docker checkpoints."""
import getpass
import json
import os
import subprocess
from pathlib import Path

import typer
import yaml

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.mini_checkpoint import Coordinator, Store
from minisweagent.mini_checkpoint.coordinator import BoundaryStop
from minisweagent.mini_checkpoint.environment import DockerIO, validate_config
from minisweagent.mini_checkpoint.storage import atomic_json, canonical, locked, read_json

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


def make_model(config: dict, name: str | None = None):
    from minisweagent.models.litellm_model import LitellmModel
    from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
    from minisweagent.models.test_models import DeterministicModel
    from minisweagent.mini_checkpoint.model import HTTPChatModel
    classes = {c.__module__ + '.' + c.__name__: c for c in (LitellmModel, LitellmTextbasedModel, DeterministicModel, HTTPChatModel)}
    name = name or config.pop('model_class', 'minisweagent.models.litellm_model.LitellmModel')
    if name not in classes:
        raise ValueError('Model is not registered for checkpoint restoration')
    return classes[name](**config)


def credentials(prompt_key: bool) -> None:
    if prompt_key:
        os.environ['MODEL_API_KEY'] = getpass.getpass('Model API key: ')


@app.command()
def run(task: Path = typer.Option(...), config: Path = typer.Option(...), store: Path = typer.Option(...), branch: str = 'baseline', every: int = 1,
        stop_after: int = 0, prompt_key: bool = False):
    """Run a task with joined snapshots. --stop-after exits at a durable nonterminal boundary."""
    credentials(prompt_key)
    settings = yaml.safe_load(config.read_text())
    storage = Store(store)
    with locked(storage.root):
        storage.branch(branch)
    model = make_model(dict(settings['model']))
    validate_config(settings['environment'])
    env = DockerEnvironment(**settings['environment'])
    docker = DockerIO(env)
    coordinator = Coordinator(storage, branch, every=every)
    agent_config = dict(settings['agent'])
    if not agent_config.get('output_path'):
        agent_config['output_path'] = storage.root / 'runs' / (coordinator.run_id + '.traj.json')
    agent = DefaultAgent(model, env, **agent_config)
    agent._checkpoint_coordinator = coordinator
    coordinator.stop_after = stop_after
    try:
        result = agent.run(task.read_text())
        print(json.dumps({'result': result, 'head': coordinator.parent, 'captures': coordinator.events}))
    except BoundaryStop:
        print(json.dumps({'stopped_at_boundary': coordinator.parent, 'captures': coordinator.events}))
    finally:
        docker.close()


@app.command()
def inspect(store: Path = typer.Option(...), checkpoint: str = typer.Option(...)):
    """Inspect a node without loading executable checkpoint content."""
    node = Store(store).chain(checkpoint)[-1]
    print(json.dumps({k: v for k, v in node.items() if k not in ('environment', 'agent_state', 'audit')}, indent=2))


@app.command()
def verify(store: Path = typer.Option(...), checkpoint: str = typer.Option(...)):
    """Verify the entire ancestor and object closure before allocating a container."""
    print(json.dumps(Store(store).verify(checkpoint), indent=2))


@app.command()
def fork(store: Path = typer.Option(...), checkpoint: str = typer.Option(...), new_branch: str = typer.Option(...), intervention: Path | None = None):
    """Create an immutable fork reference; execution is a separate resume attempt."""
    storage = Store(store)
    with locked(storage.root):
        record = storage.branch(new_branch, checkpoint, read_json(intervention) if intervention else None)
    print(json.dumps(record, indent=2))


@app.command()
def resume(store: Path = typer.Option(...), checkpoint: str = typer.Option(...), new_branch: str = typer.Option(...), config: Path | None = None,
           intervention: Path | None = None, stop_after: int = 0, prompt_key: bool = False,
           artifacts: Path | None = None):
    """Restore into a new owned container and new Agent, then continue the loop."""
    credentials(prompt_key)
    storage = Store(store)
    storage.verify(checkpoint)
    node = storage.chain(checkpoint)[-1]
    settings = yaml.safe_load(config.read_text()) if config else {}
    model_config = dict(settings.get('model', node['agent_state']['config']['model']['config']))
    model_type = model_config.pop('model_class', node['agent_state']['model_state']['type'])
    model = make_model(model_config, model_type)
    change = read_json(intervention) if intervention else None
    path = storage.root / 'branches' / (new_branch + '.json')
    with locked(storage.root):
        if not path.exists():
            storage.branch(new_branch, checkpoint, change)
        else:
            branch = read_json(path)
            if branch['head_checkpoint_id'] != checkpoint or branch['intervention'] != change:
                raise ValueError('Resume branch does not match the requested checkpoint/intervention')
    coordinator = Coordinator(storage, new_branch)
    coordinator.stop_after = stop_after
    agent = coordinator.restore_agent(checkpoint, model, intervention=change, agent_overrides=settings.get('agent'), environment_overrides=settings.get('environment'))
    docker = DockerIO(agent.env)
    try:
        try:
            result = agent.continue_run()
            print(json.dumps({'result': result, 'head': coordinator.parent, 'captures': coordinator.events}))
        except BoundaryStop:
            print(json.dumps({'stopped_at_boundary': coordinator.parent, 'captures': coordinator.events}))
        if artifacts:
            artifacts.mkdir(parents=True, exist_ok=False)
            subprocess.run([agent.env.config.executable, 'cp', agent.env.container_id + ':/app/.', str(artifacts)], check=True)
    finally:
        docker.close()


@app.command(name='export')
def export_closure(store: Path = typer.Option(...), checkpoint: str = typer.Option(...), output: Path = typer.Option(...), with_image: bool = False):
    """Export the selected ancestors and required pack prefixes; optionally include the base image."""
    storage = Store(store)
    with locked(storage.root):
        storage.verify(checkpoint)
        chain = storage.chain(checkpoint)
        output.mkdir(parents=True, exist_ok=False)
        target = Store(output)
        base_id = chain[0]['base_environment_id']
        target.publish('bases', storage.record('bases', base_id))
        limits = {}
        for node in chain:
            target.publish('nodes', node)
            for record in node['environment'].values():
                if ref := record.get('ref'):
                    limits[ref['pack']] = max(limits.get(ref['pack'], 0), ref['offset'] + ref['size'])
        for name, limit in limits.items():
            path = target.root / 'packs' / (name + '.pack')
            path.parent.mkdir(exist_ok=True)
            with (storage.root / 'packs' / (name + '.pack')).open('rb') as source, path.open('xb') as dest:
                remaining = limit
                while remaining:
                    block = source.read(min(1024**2, remaining))
                    if not block:
                        raise ValueError('Truncated source pack')
                    dest.write(block)
                    remaining -= len(block)
        target.verify(checkpoint)
        if with_image:
            image = storage.record('bases', base_id)['environment']['image_id']
            subprocess.run(['docker', 'image', 'save', '-o', str(output / 'base-image.tar'), image], check=True)
        atomic_json(output / 'export.json', {'checkpoint': checkpoint, 'image_included': with_image})
    print(json.dumps({'directory': str(output), 'checkpoint': checkpoint}))


@app.command()
def recover(store: Path = typer.Option(...)):
    """Unpause exact recorded containers after a dead capture process (same host only)."""
    import socket
    storage = Store(store)
    recovered = []
    with locked(storage.root):
        for lease in (storage.root / 'leases').glob('*.json'):
            value = read_json(lease)
            if value['host'] != socket.gethostname():
                raise ValueError('Capture lease belongs to a different host')
            try:
                os.kill(value['pid'], 0)
            except ProcessLookupError:
                pass
            else:
                raise ValueError('Capture process is still alive')
            info = subprocess.run(['docker', 'inspect', value['container_id']], capture_output=True, text=True)
            if info.returncode == 0:
                record = json.loads(info.stdout)[0]
                if record['Id'] != value['container_id'] or record['Image'] != value['image_id']:
                    raise ValueError('Capture lease/container mismatch')
                if record['State']['Paused']:
                    subprocess.run(['docker', 'unpause', value['container_id']], check=True, capture_output=True)
                recovered.append(value['container_id'])
            lease.unlink()
    print(json.dumps({'recovered_containers': recovered}))


from minisweagent.mini_checkpoint.tree_cli import app as tree_app
app.add_typer(tree_app, name='tree')


if __name__ == '__main__':
    app()
