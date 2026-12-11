"""Synchronous mini boundary adapter over the transactional tree Repository."""
import socket
import tempfile
import threading
import time
from pathlib import Path

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.mini_checkpoint.agent_adapter import effective_config, freeze, restore, revision, secrets_for, model_state, SECRET
from minisweagent.mini_checkpoint.coordinator import BoundaryStop
from minisweagent.mini_checkpoint.environment import DockerIO, QuiescenceError, validate_config
from minisweagent.mini_checkpoint.repository import Repository, Conflict, InjectedCrash
from minisweagent.mini_checkpoint.storage import canonical, digest
from minisweagent.mini_checkpoint.tree_storage import SegmentPack


class TreeCoordinator:
    def __init__(self, repository: Repository, run: dict, *, every: int = 1, stop_after: int = 0):
        if every < 1:
            raise ValueError('Checkpoint interval must be positive')
        self.repository, self.run = repository, run
        self.run_id, self.owner, self.fence = run['id'], run['owner_token'], run['fencing_token']
        self.parent = run['source_checkpoint_id']
        self.base_id = repository.get_checkpoint(self.parent)['base_id'] if self.parent else None
        self.inherited_cursor = repository.get_checkpoint(self.parent)['audit_cursor'] if self.parent else 0
        self.every, self.stop_after, self.last_cursor = every, stop_after, None
        self.events, self.resources = [], []
        self._stop = threading.Event()
        self._ready = False
        self.restore_seconds = None
        self.agent = None
        self.initial_meter_cost = 0.0
        self._thread = threading.Thread(target=self._keepalive, daemon=True)
        self._thread.start()

    def _keepalive(self) -> None:
        while not self._stop.wait(min(10, self.repository.lease_seconds / 3)):
            try:
                self.repository.heartbeat(self.run_id, self.owner, self.fence, running=self._ready)
            except Conflict:
                return

    def own_environment(self, env: DockerEnvironment) -> str:
        import os
        info = DockerIO(env).inspect()
        identity = {k: info[k] for k in ('Id', 'Image', 'Name', 'Created')}
        identity.update(container_id=info['Id'], host=socket.gethostname(), host_pid=os.getpid())
        resource = self.repository.register_resource(self.run_id, self.owner, self.fence, identity)
        self.resources.append((resource, env))
        return resource

    def record_messages(self, agent: DefaultAgent, messages: list[dict]) -> None:
        self.agent = agent
        raw = canonical(messages)
        if any(value in raw for value in secrets_for(agent)):
            raise ValueError('Credential in raw audit')
        self.repository.append_events(self.run_id, self.owner, messages, inherited_cursor=self.inherited_cursor)

    def before_query(self, agent: DefaultAgent) -> None:
        self.agent = agent
        if self.parent and self.repository.get_checkpoint(self.parent)['resume_phase'] == 'terminal':
            raise Conflict('Terminal checkpoints are inspect-only')
        self._ready = True
        self.repository.heartbeat(self.run_id, self.owner, self.fence)

    def before_model_request(self, agent: DefaultAgent) -> None:
        self.repository.heartbeat(self.run_id, self.owner, self.fence)
        prepare = getattr(agent.model, '_prepare_messages_for_api', None)
        visible = prepare(agent.messages) if prepare else agent.messages
        self.repository.lifecycle(self.run_id, {'kind': 'agent_model_request', 'input_sha256': digest(visible), 'message_cursor': len(agent.messages), 'model_call_cursor': agent.n_calls, 'provider_retry_attempts': None})

    def at_boundary(self, agent: DefaultAgent, boundary: str):
        try:
            return self.capture(agent, boundary)
        except QuiescenceError:
            self.repository.lifecycle(self.run_id, {'kind': 'checkpoint_deferred', 'boundary': boundary, 'reason': 'task processes running', 'head': self.parent})
            if boundary == 'initial':
                raise
            return None

    def capture(self, agent: DefaultAgent, boundary: str, *, operation_id: str | None = None, crash_at: str | None = None):
        if operation_id:
            with self.repository.catalog.connect() as db:
                old = db.execute('SELECT * FROM operations WHERE id=? AND run_id=?', (operation_id, self.run_id)).fetchone()
            if old and old['status'] == 'committed':
                return old['checkpoint_id']
        if not agent._at_decision_boundary:
            raise ValueError('Cannot capture query-inflight or partial actions')
        if boundary == 'after_step' and agent._completed_steps % self.every:
            return None
        cursor = (agent.n_calls, agent._completed_steps, len(agent.messages), boundary)
        if cursor == self.last_cursor:
            return self.parent
        started = time.time()
        state = freeze(agent, boundary, agent._completed_steps, max(0, started - agent._start_time))
        operation = self.repository.begin_operation(self.run_id, self.owner, self.fence, digest({'state': state, 'parent': self.parent}), operation_id)
        staging = self.repository.payloads.stage(operation['id'])
        docker, paused = DockerIO(agent.env), False
        try:
            contract = docker.validate()
            secrets = secrets_for(agent)
            if any(value in canonical(contract) for value in secrets) or any(SECRET.search(item.split('=', 1)[0]) for item in contract['image_env']):
                raise ValueError('Credential-bearing base configuration')
            if self.base_id is None:
                with self.repository.catalog.connect() as db:
                    cached = db.execute('SELECT id FROM bases WHERE contract_digest=?', (digest(contract),)).fetchone()
                if cached:
                    self.base_id = cached['id']
                else:
                    base_env = DockerEnvironment(**(agent.env.config.model_dump() | {'image': contract['image_id']}))
                    resource = self.own_environment(base_env)
                    try:
                        base_io = DockerIO(base_env)
                        base_io.validate()
                        base_files = base_io.scan({}, None, secrets, self.repository.quota)
                        self.base_id = self.repository.create_base(contract, base_files)
                    finally:
                        DockerIO(base_env).close()
                        self.repository.release_resource(resource)
            base = self.repository.base(self.base_id)
            if base['contract'] != contract:
                raise ValueError('Base/environment contract drift')
            previous = self.repository.environment(self.parent) if self.parent else base['filesystem']
            docker.pause()
            paused = True
            if len(docker.call('top', agent.env.container_id, '-eo', 'pid,ppid,args').strip().splitlines()) != 2:
                raise QuiescenceError('Process set changed before capture')
            pack = SegmentPack(self.repository, staging)
            current = docker.scan(previous, pack, secrets, self.repository.quota)
            docker.unpause()
            paused = False
            delta = {'schema': 'mini-tree-env-v1', 'changes': {name: item for name, item in current.items() if previous.get(name) != item}, 'deletions': sorted(set(previous) - set(current))}
            checkpoint = self.repository.publish_snapshot(self.run_id, self.owner, self.fence, operation, state, self.base_id, delta, pack, crash_at=crash_at)
            self.parent, self.last_cursor = checkpoint, cursor
            event = {'checkpoint': checkpoint, 'capture_seconds': time.time() - started, 'peak_rss_bytes': __import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss * (1 if __import__('sys').platform == 'darwin' else 1024)}
            self.events.append(event)
            self.repository.lifecycle(self.run_id, {'kind': 'checkpoint_committed', **event})
            if self.stop_after and boundary == 'after_step' and agent._completed_steps >= self.stop_after:
                raise BoundaryStop()
            return checkpoint
        except BaseException as error:
            if not isinstance(error, InjectedCrash):
                with self.repository.catalog.transaction() as db:
                    db.execute("UPDATE operations SET status='aborted',error_kind=?,updated_at=? WHERE id=? AND status!='committed'", (type(error).__name__, time.time(), operation['id']))
            self.repository.lifecycle(self.run_id, {'kind': 'capture_exception', 'operation_id': operation['id'], 'error_type': type(error).__name__})
            raise
        finally:
            try:
                if paused:
                    docker.unpause()
            finally:
                agent._start_time += time.time() - started

    def restore_agent(self, model, *, agent_overrides=None, environment_overrides=None) -> DefaultAgent:
        if not self.parent:
            raise ValueError('Run has no source checkpoint')
        plan = self.repository.resolve_restore_plan(self.parent, verify=True)
        if plan['resume_phase'] != 'next_query':
            raise ValueError('Terminal node is inspect-only')
        if not self.repository.check_base_image(plan['base_environment_id'])['available']:
            raise Conflict('Pinned base image is unavailable; restore the exact image first')
        state = self.repository.load_agent(self.parent)
        if environment_overrides and set(environment_overrides) - {'timeout', 'timeout_recovery'}:
            raise ValueError('Unsupported environment intervention')
        env_config = state['config']['environment'] | (environment_overrides or {}) | {'image': plan['base_contract']['image_id']}
        validate_config(env_config)
        env = DockerEnvironment(**env_config)
        docker = DockerIO(env)
        started = time.time()
        try:
            self.own_environment(env)
            if docker.validate() != plan['base_contract']:
                raise ValueError('Image/platform/network contract mismatch')
            previous = self.repository.base(plan['base_environment_id'])['filesystem']
            pack = SegmentPack(self.repository)
            with tempfile.TemporaryDirectory(prefix='mini-tree-restore-') as temporary:
                for checkpoint_id in plan['checkpoint_ids']:
                    delta = self.repository.read_artifact_json(self.repository.manifest(checkpoint_id)['environment']['artifact_id'])
                    current = dict(previous)
                    for name in delta['deletions']:
                        current.pop(name, None)
                    current.update(delta['changes'])
                    docker.apply(previous, current, pack, Path(temporary))
                    previous = current
            actual = docker.scan(previous, None, [], self.repository.quota)
            clean = lambda files: {name: {k: v for k, v in item.items() if k != 'ref'} for name, item in files.items()}
            if clean(actual) != clean(previous):
                raise ValueError('Restored filesystem mismatch')
            agent = DefaultAgent(model, env, **(state['config']['agent'] | (agent_overrides or {})))
            change = self.repository.adapter_intervention(state, effective_config(agent), revision(), self.run_id)
            restore(agent, state, change)
            agent.config.output_path = self.repository.root / 'runs' / self.run_id / 'trajectory.json'
            agent._checkpoint_coordinator = self
            self.agent = agent
            self.initial_meter_cost = state['cost']
            self._ready = True
            self.repository.heartbeat(self.run_id, self.owner, self.fence)
            self.restore_seconds = time.time() - started
            self.repository.lifecycle(self.run_id, {'kind': 'restore_complete', 'seconds': self.restore_seconds, 'checkpoint_id': self.parent})
            return agent
        except BaseException:
            docker.close()
            raise

    def close(self, status: str, metrics: dict | None = None) -> None:
        live = {}
        if self.agent is not None:
            pseudo = {'model_state': model_state(self.agent.model), 'messages': self.agent.messages}
            known = self.repository.cost_known(pseudo) and (self.run['inherited_cost'] is not None or not self.run['inherited_calls'])
            live = {'continuation_calls': self.agent.n_calls - self.run['inherited_calls'], 'budget_meter_cost': self.agent.cost, 'continuation_cost': self.agent.cost - self.initial_meter_cost if known else None, 'task_seconds': max(0, time.time() - self.agent._start_time - self.run['inherited_seconds']), 'consecutive_format_errors': self.agent.n_consecutive_format_errors}
        self._stop.set()
        self._thread.join(timeout=15)
        for resource, env in self.resources:
            try:
                DockerIO(env).close()
                self.repository.release_resource(resource)
            except Exception as error:
                self.repository.lifecycle(self.run_id, {'kind': 'cleanup_failure', 'resource_id': resource, 'error_type': type(error).__name__})
                raise
        summary = {'captures': len(self.events), 'capture_seconds': sum(e['capture_seconds'] for e in self.events), 'peak_rss_bytes': max([e['peak_rss_bytes'] for e in self.events] + [0]), 'restore_seconds': self.restore_seconds}
        self.repository.finish_run(self.run_id, self.owner, self.fence, status, summary | live | (metrics or {}))
