"""Explicit local tree/RSI commands. Read-only inspection never creates an Agent."""
import hashlib
import json
from pathlib import Path

import typer
import yaml

from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig
from minisweagent.mini_checkpoint.agent_adapter import effective_config, model_state, revision, sanitized
from minisweagent.mini_checkpoint.coordinator import BoundaryStop
from minisweagent.mini_checkpoint.environment import DockerIO, validate_config
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.storage import digest, read_json
from minisweagent.mini_checkpoint.tree_coordinator import TreeCoordinator

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


def credentials(prompt_key):
    from minisweagent.mini_checkpoint.cli import credentials as inject
    inject(prompt_key)


def make_model(config, name=None):
    from minisweagent.mini_checkpoint.cli import make_model as factory
    return factory(config, name)


def emit(value) -> None:
    print(json.dumps(value, indent=2))


def configured(model, agent: dict, environment: dict) -> dict:
    cfg = AgentConfig(**agent).model_dump(mode='json')
    cfg.pop('checkpoint_dir', None)
    cfg.pop('output_path', None)
    env = DockerEnvironmentConfig(**environment).model_dump(mode='json')
    env.pop('image')
    return {'agent': cfg, 'model': model_state(model) | {'cursor': None}, 'environment': sanitized(env)}


def revision_manifest(config: dict) -> dict:
    return revision() | {'templates': {k: config['agent'][k] for k in ('system_template', 'instance_template')}}


def batch_spec(task: str, revision_id: str, config: dict, *, source=None, verifier='unknown', intervention=None) -> dict:
    return {'task_ids': [task], 'source_checkpoint_ids': [source] if source else [],
            'baseline_revision_id': revision_id, 'candidate_revision_id': revision_id,
            'intervention_ids': [intervention] if intervention else [], 'model': config['model'],
            'budget_policy': 'inherit task calls/cost/time; new process global counters only',
            'repetitions': 1, 'random_settings': {}, 'verifier_digest': verifier,
            'metrics': ['continuation_calls','continuation_tokens','continuation_cost','task_seconds','new_payload_bytes','score']}


@app.command()
def init(store: Path = typer.Option(...)):
    repo = Repository(store)
    emit({'store': str(repo.root), 'catalog_version': 2, 'local_only': True})


@app.command()
def batches(store: Path = typer.Option(...), cursor: str | None = None, limit: int = 50):
    emit(Repository(store).list_batches(cursor, limit))


@app.command(name='batch-create')
def batch_create(store: Path = typer.Option(...), spec: Path = typer.Option(...), name: str = 'experiment'):
    emit({'batch_id': Repository(store).create_batch(name, read_json(spec))})


@app.command()
def runs(store: Path = typer.Option(...), batch: str | None = None, task: str | None = None, status: str | None = None, cursor: str | None = None, limit: int = 50):
    emit(Repository(store).list_runs(batch, task, status, cursor, limit))


@app.command()
def inspect(store: Path = typer.Option(...), checkpoint: str = typer.Option(...)):
    emit(Repository(store).get_checkpoint(checkpoint))


@app.command()
def children(store: Path = typer.Option(...), checkpoint: str = typer.Option(...), cursor: str | None = None, limit: int = 100):
    emit(Repository(store).children(checkpoint, cursor, limit))


@app.command()
def ancestors(store: Path = typer.Option(...), checkpoint: str = typer.Option(...), limit: int = 100):
    emit(Repository(store).ancestors(checkpoint, limit))


@app.command(name='restore-plan')
def restore_plan(store: Path = typer.Option(...), checkpoint: str = typer.Option(...), verify: bool = False):
    emit(Repository(store).resolve_restore_plan(checkpoint, verify=verify))


@app.command()
def events(store: Path = typer.Option(...), run: str | None = None, checkpoint: str | None = None, after_seq: int = -1, limit: int = 200):
    if bool(run) == bool(checkpoint):
        raise typer.BadParameter('Choose run suffix or checkpoint logical history')
    repo = Repository(store)
    emit(repo.list_events(run, after_seq, limit) if run else repo.logical_events(checkpoint, after_seq, limit))


@app.command(name='locate-step')
def locate_step(store: Path = typer.Option(...), branch: str = typer.Option(...), after_step: int | None = None, before_step: int | None = None):
    emit(Repository(store).find_step(branch, after_step=after_step, before_step=before_step))


@app.command()
def fork(store: Path = typer.Option(...), checkpoint: str = typer.Option(...), batch: str = typer.Option(...), name: str = 'candidate'):
    repo = Repository(store)
    cp = repo.get_checkpoint(checkpoint)
    emit({'branch_id': repo.fork(checkpoint, name, batch, cp['task_id'])})


@app.command()
def run(store: Path = typer.Option(...), task: Path = typer.Option(...), config: Path = typer.Option(...), name: str = 'baseline', dataset_revision: str = 'unversioned', verifier_digest: str = 'unknown', stop_after: int = 0, every: int = 1, prompt_key: bool = False):
    credentials(prompt_key)
    repo = Repository(store)
    repo.reconcile(verify_payloads=False)
    settings = yaml.safe_load(config.read_text())
    model = make_model(dict(settings['model']))
    validate_config(settings['environment'])
    effective = configured(model, settings['agent'], settings['environment'])
    task_id = repo.create_task(task.name, dataset_revision, hashlib.sha256(task.read_bytes()).hexdigest(), verifier_digest)
    rev = repo.create_revision(revision_manifest(effective))
    batch = repo.create_batch(name, batch_spec(task_id, rev, effective, verifier=verifier_digest))
    branch = repo.fork(None, name, batch, task_id)
    attempt = repo.start_run(branch, rev, digest(effective))
    coordinator = TreeCoordinator(repo, attempt, every=every, stop_after=stop_after)
    status, env = 'failed', None
    try:
        env = DockerEnvironment(**settings['environment'])
        coordinator.own_environment(env)
        agent = DefaultAgent(model, env, **settings['agent'])
        agent.config.output_path = repo.root / 'runs' / attempt['id'] / 'trajectory.json'
        agent._checkpoint_coordinator = coordinator
        try:
            outcome = agent.run(task.read_text())
        except BoundaryStop:
            outcome = {'exit_status': 'boundary_stop'}
        status = 'completed'
        emit({'batch_id': batch, 'task_id': task_id, 'branch_id': branch, 'run_id': attempt['id'], 'head': coordinator.parent, 'outcome': outcome})
    finally:
        coordinator.close(status)
        if env:
            DockerIO(env).close()


def _continue(repo: Repository, branch: str, settings: dict, intervention: str | None, tail_policy: str, stop_after: int):
    repo.reconcile(verify_payloads=False)
    head = repo.get_branch(branch)['head_checkpoint_id']
    state = repo.load_agent(head)
    model_cfg = dict(settings.get('model', state['model_state']['config']))
    model_type = model_cfg.pop('model_class', state['model_state']['type'])
    model = make_model(model_cfg, model_type)
    agent_cfg = state['config']['agent'] | settings.get('agent', {})
    env_cfg = state['config']['environment'] | settings.get('environment', {})
    env_cfg['image'] = repo.base(repo.get_checkpoint(head)['base_id'])['contract']['image_id']
    effective = configured(model, agent_cfg, env_cfg)
    rev = repo.create_revision(revision_manifest(effective))
    attempt = repo.start_run(branch, rev, digest(effective), intervention_id=intervention, tail_policy=tail_policy)
    coordinator = TreeCoordinator(repo, attempt, stop_after=stop_after)
    status = 'failed'
    try:
        agent = coordinator.restore_agent(model, agent_overrides=settings.get('agent'), environment_overrides=settings.get('environment'))
        try:
            outcome = agent.continue_run()
        except BoundaryStop:
            outcome = {'exit_status': 'boundary_stop'}
        status = 'completed'
        emit({'run_id': attempt['id'], 'branch_id': branch, 'head': coordinator.parent, 'outcome': outcome})
    finally:
        coordinator.close(status)


@app.command(name='continue')
def continue_branch(store: Path = typer.Option(...), branch: str = typer.Option(...), config: Path | None = None, intervention: str | None = None, tail_policy: str = 'reject', stop_after: int = 0, prompt_key: bool = False):
    """Continue the latest head with a new attempt; never rewind the branch."""
    credentials(prompt_key)
    _continue(Repository(store), branch, yaml.safe_load(config.read_text()) if config else {}, intervention, tail_policy, stop_after)


@app.command()
def resume(store: Path = typer.Option(...), checkpoint: str = typer.Option(...), batch: str = typer.Option(...), name: str = 'continuation', config: Path | None = None, intervention: str | None = None, tail_policy: str = 'reject', stop_after: int = 0, prompt_key: bool = False):
    """Fork the selected old checkpoint into a NEW branch, then execute a new attempt."""
    credentials(prompt_key)
    repo = Repository(store)
    branch = repo.fork(checkpoint, name, batch, repo.get_checkpoint(checkpoint)['task_id'])
    _continue(repo, branch, yaml.safe_load(config.read_text()) if config else {}, intervention, tail_policy, stop_after)


@app.command()
def intervention(store: Path = typer.Option(...), source_revision: str = typer.Option(...), target_revision: str = typer.Option(...), changes: Path = typer.Option(...), reason: str = typer.Option(...)):
    emit({'intervention_id': Repository(store).create_intervention(source_revision, target_revision, read_json(changes), reason)})


@app.command()
def evaluate(store: Path = typer.Option(...), run: str = typer.Option(...), verifier_digest: str = typer.Option(...), score: Path = typer.Option(...), checkpoint: str | None = None, evidence: Path | None = None, status: str = 'completed'):
    emit({'evaluation_id': Repository(store).evaluate(run, verifier_digest, status, read_json(score), checkpoint_id=checkpoint, evidence=evidence)})


@app.command(name='pair')
def pair_runs(store: Path = typer.Option(...), batch: str = typer.Option(...), source: str = typer.Option(...), control: str = typer.Option(...), candidate: str = typer.Option(...), repetition: int = 0):
    emit({'pair_id': Repository(store).comparison_pair(batch, source, repetition, control, candidate)})


@app.command()
def compare(store: Path = typer.Option(...), control: str = typer.Option(...), candidate: str = typer.Option(...)):
    emit(Repository(store).compare_runs(control, candidate))


@app.command()
def cancel(store: Path = typer.Option(...), run: str = typer.Option(...)):
    Repository(store).cancel_run(run)
    emit({'run_id': run, 'cancel_requested': True})


@app.command()
def reconcile(store: Path = typer.Option(...), cleanup: bool = False):
    emit(Repository(store).reconcile(cleanup=cleanup))


@app.command()
def pin(store: Path = typer.Option(...), kind: str = typer.Option(...), target: str = typer.Option(...), reason: str = typer.Option(...)):
    emit({'pin_id': Repository(store).pin(kind, target, reason)})


@app.command()
def unpin(store: Path = typer.Option(...), pin: str = typer.Option(...)):
    Repository(store).unpin(pin)
    emit({'removed_pin': pin})


@app.command()
def retire(store: Path = typer.Option(...), branch: str = typer.Option(...)):
    Repository(store).retire_branch(branch)
    emit({'retired_branch': branch})


@app.command()
def gc(store: Path = typer.Option(...), grace_seconds: float = 86400, apply: bool = False):
    emit(Repository(store).gc(grace_seconds, dry_run=not apply))


@app.command(name='archive-payload')
def archive_payload(store: Path = typer.Option(...), checkpoint: str = typer.Option(...)):
    emit(Repository(store).archive_unretained(checkpoint))


@app.command()
def backup(store: Path = typer.Option(...), output: Path = typer.Option(...)):
    emit(Repository(store).backup(output))


@app.command(name='export')
def export_checkpoint(store: Path = typer.Option(...), checkpoint: str = typer.Option(...), output: Path = typer.Option(...)):
    emit(Repository(store).backup(output, checkpoint_id=checkpoint))


@app.command()
def serve(store: Path = typer.Option(...), port: int = 8765,
          evolution: Path | None = typer.Option(None, help='Optional Evolver monitor snapshot JSON')):
    from minisweagent.mini_checkpoint.server import serve as run_server
    run_server(Repository(store), port=port, evolution=evolution)


@app.command(name='import-legacy')
def import_legacy_store(store: Path = typer.Option(...), source: Path = typer.Option(...), checkpoint: str = typer.Option(...), name: str = 'legacy', dataset_revision: str = 'legacy-unversioned', verifier_digest: str = 'unknown'):
    from minisweagent.mini_checkpoint.tree_import import import_legacy
    emit(import_legacy(Repository(store), source, checkpoint, name=name, dataset_revision=dataset_revision, verifier_digest=verifier_digest))


@app.command(name='revision-create')
def revision_create(store: Path = typer.Option(...), config: Path = typer.Option(...)):
    settings = yaml.safe_load(config.read_text())
    model = make_model(dict(settings['model']))
    effective = configured(model, settings['agent'], settings['environment'])
    manifest = revision_manifest(effective)
    emit({'revision_id': Repository(store).create_revision(manifest), 'manifest': manifest, 'effective_config': effective})


@app.command(name='operation')
def operation_status(store: Path = typer.Option(...), operation: str = typer.Option(...)):
    emit(Repository(store).get_operation(operation))


@app.command(name='base-check')
def base_check(store: Path = typer.Option(...), base: str = typer.Option(...)):
    emit(Repository(store).check_base_image(base))


@app.command(name='harbor')
def harbor_trial(task: Path = typer.Option(...), store: Path = typer.Option(...), output: Path = typer.Option(...),
                 config: Path | None = None, checkpoint: str | None = None, verify_only: bool = False,
                 intervention: str | None = None, every: int = 1, tail_policy: str = 'reject', prompt_key: bool = False):
    """Run a Harbor trial with checkpoints and automatic verifier/evaluation registration."""
    credentials(prompt_key)
    from minisweagent.mini_checkpoint.harbor_runner import run
    report = run(task=task, store=store, output=output, config=config, checkpoint=checkpoint,
                 verify_only=verify_only, intervention=intervention, every=every, tail_policy=tail_policy)
    emit(report)
    if report['status'] != 'completed':
        raise typer.Exit(1)
