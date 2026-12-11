"""Run the real Harbor Trial lifecycle and attach its immutable evaluation to a checkpoint."""
import asyncio
import hashlib
import json
import re
from pathlib import Path

from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.mini_checkpoint.harbor_artifacts import artifact_paths
from minisweagent.mini_checkpoint.storage import atomic_json


def directory_digest(task: Path, names: tuple[str, ...]) -> str:
    sha = hashlib.sha256()
    for name in names:
        root = task / name
        paths = sorted(root.rglob('*')) if root.is_dir() else [root]
        for path in paths:
            if '__pycache__' in path.parts or path.suffix == '.pyc' or not path.is_file():
                continue
            if path.is_symlink():
                raise ValueError('Task definition symlinks are unsupported')
            sha.update(str(path.relative_to(task)).encode() + b'\0')
            sha.update(hashlib.sha256(path.read_bytes()).digest())
    return sha.hexdigest()


async def run_trial(*, task: Path, store: Path, output: Path, config: Path | None = None,
                    checkpoint: str | None = None, verify_only: bool = False, every: int = 1,
                    intervention: str | None = None, tail_policy: str = 'reject',
                    handoff: dict | None = None, worker_source: Path | None = None,
                    worker_launcher: list[str] | None = None, worker_source_sha256: str | None = None) -> dict:
    from harbor.models.task.task import Task
    from harbor.models.trial.config import TrialConfig
    from harbor.trial.trial import Trial

    task, store, output = task.resolve(), store.resolve(), output.resolve()
    definition = Task(task)
    if definition.has_steps or definition.config.environment.os.value != 'linux':
        raise ValueError('The Harbor integration supports single-step Linux tasks')
    paths = artifact_paths(definition.config.artifacts)
    if definition.config.environment.mcp_servers or definition.config.environment.skills_dir:
        raise ValueError('MCP and injected skills are unsupported by this adapter')
    if (task / 'environment/docker-compose.yaml').exists() or (task / 'environment/docker-compose.yml').exists() or definition.config.environment.env:
        raise ValueError('Service-compose tasks and task-injected environment variables are not supported')
    if not checkpoint and not config:
        raise ValueError('A new run requires --config')
    if handoff and (not checkpoint or verify_only or intervention):
        raise ValueError("Context continuation requires a source without an exact-state intervention")
    if handoff and handoff.get("source_checkpoint_id") != checkpoint:
        raise ValueError("Handoff source does not match checkpoint")
    if verify_only and not checkpoint:
        raise ValueError('--verify-only requires --checkpoint')
    if every < 1 or tail_policy not in {'reject', 'discard-in-isolated-clone'}:
        raise ValueError('Invalid checkpoint cadence or tail policy')
    if output.exists():
        raise FileExistsError('Use a new Harbor output directory')
    quota = max(4 * 1024**3, (definition.config.environment.storage_mb or 4096) * 1024**2)
    repo = Repository(store, quota=quota)
    if config:
        import yaml
        settings = yaml.safe_load(config.read_text())
        repo._safe(settings)
    else:
        settings = {}
    if not verify_only:
        policy = (definition.config.agent.network_mode or definition.config.environment.network_mode).value
        if policy not in {'public', 'no-network'}:
            raise ValueError('The isolated checkpoint runtime cannot enforce this task network policy')
        runtime = dict(repo.load_agent(checkpoint)['config']['environment']) if checkpoint else {}
        runtime.update(settings.get('environment', {}))
        if policy == 'no-network' and '--network=none' not in runtime.get('run_args', []):
            raise ValueError('Task requires no-network; set the checkpoint Docker run_args to --network=none')
        limits = {}
        for value in runtime.get('run_args', []):
            if value.startswith('--cpus='):
                limits['cpu'] = float(value.split('=', 1)[1])
            if value.startswith('--memory='):
                match = re.fullmatch(r'--memory=([0-9]+)([kKmMgG]?)', value)
                if not match:
                    raise ValueError('Invalid memory limit')
                limits['memory'] = int(match[1]) * {'': 1, 'k': 1024, 'm': 1024**2, 'g': 1024**3}[match[2].lower()]
        if (not 0 < limits.get('cpu', 0) <= definition.config.environment.cpus
                or not 0 < limits.get('memory', 0) <= definition.config.environment.memory_mb * 1024**2
                or definition.config.environment.gpus):
            raise ValueError('Use explicit CPU/memory limits within the task contract; GPU tasks are unsupported')
    task_digest = directory_digest(task, ('instruction.md', 'task.toml', 'environment', 'tests'))
    verifier_digest = directory_digest(task, ('task.toml', 'tests'))
    options = dict(store=str(store), config=str(config.resolve()) if config else None, checkpoint=checkpoint,
                   verify_only=verify_only, task_digest=task_digest, verifier_digest=verifier_digest,
                   every=every, intervention=intervention, tail_policy=tail_policy, handoff=handoff)
    if worker_source:
        options.update(worker_source=str(worker_source.resolve()), worker_launcher=worker_launcher or [], worker_source_sha256=worker_source_sha256)
    if checkpoint and worker_source:
        base_id = repo.get_checkpoint(checkpoint)["base_id"]
        options["harbor_image"] = repo.base(base_id)["contract"]["image_id"]
    options.update(artifact_paths=paths, quota_bytes=quota, task_name=task.name)
    cfg = TrialConfig.model_validate({'task': {'path': str(task)}, 'trials_dir': str(output.parent),
        'trial_name': output.name, 'agent': {'import_path': 'minisweagent.mini_checkpoint.harbor_agent:CheckpointHarborAgent', 'kwargs': options},
        # Harbor's --rmi local can remove the image ID used by checkpoint restores.
        'environment': {'type': 'docker', 'delete': False}, 'verifier': {'disable': False}})
    trial = await Trial.create(cfg)
    result = await trial.run()
    # Harbor has completed verification and finalized result.json at this point.
    metadata_path = trial.agent.logs_dir / 'checkpoint-result.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    checkpoint = metadata.get('checkpoint_id') if handoff else metadata.get('checkpoint_id') or checkpoint
    rewards = result.verifier_result.rewards if result.verifier_result else None
    score = {'rewards': rewards, 'harbor_trial_id': str(result.id), 'task_digest': task_digest,
             'mode': 'verify-only' if verify_only else 'execute-and-verify',
             'error_type': result.exception_info.exception_type if result.exception_info else None}
    ctrf = trial.paths.verifier_dir / 'ctrf.json'
    if ctrf.exists():
        score['summary'] = json.loads(ctrf.read_text()).get('results', {}).get('summary', {})
    unchanged = task_digest == directory_digest(task, ('instruction.md', 'task.toml', 'environment', 'tests'))
    if not unchanged:
        score['error_type'] = 'TaskDefinitionChanged'
    status = 'completed' if rewards is not None and result.exception_info is None and unchanged else 'failed'
    evaluation = None
    run_id = metadata.get('run_id')
    evaluation_checkpoint = checkpoint
    if checkpoint:
        node = repo.get_checkpoint(checkpoint)
        run_id = run_id or node['run_id']
        if node['run_id'] != run_id:
            evaluation_checkpoint = None
    if run_id:
        evaluation = repo.evaluate(run_id, verifier_digest, status, score,
                                   checkpoint_id=evaluation_checkpoint, evidence=trial.paths.result_path)
    report = {'evaluation_id': evaluation, 'checkpoint_id': checkpoint, 'status': status,
              'score': score, 'verifier_digest': verifier_digest, 'output': str(output),
              'new_model_calls': metadata.get('new_model_calls'), 'task_definition_unchanged': unchanged,
              'resume_mode': metadata.get('resume_mode'), 'source_checkpoint_id': metadata.get('source_checkpoint_id'),
              'trajectory': metadata.get('trajectory'), 'run_id': run_id,
              'runtime_revision': metadata.get('runtime_revision')}
    atomic_json(output / 'checkpoint-evaluation.json', report)
    return report


def run(**kwargs) -> dict:
    return asyncio.run(run_trial(**kwargs))
