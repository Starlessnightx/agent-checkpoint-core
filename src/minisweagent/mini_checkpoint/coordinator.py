"""Synchronous joined checkpoints with immutable ancestry and branch-local packs."""
import copy
import os
import resource
import socket
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.mini_checkpoint.agent_adapter import freeze, restore, secrets_for, validate
from minisweagent.mini_checkpoint.environment import DockerIO, QuiescenceError, safe_path, validate_config
from minisweagent.mini_checkpoint.storage import Pack, atomic_json, canonical, digest, identifier, locked, read_json


class BoundaryStop(BaseException):
    """Stop only after durable publication, without synthesizing a terminal node."""


class Store:
    def __init__(self, root: Path, quota: int = 4 * 1024**3):
        self.root = Path(root).absolute()
        if self.root.resolve() != self.root:
            raise ValueError('Store path must not contain symlinks')
        self.quota = quota
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def record(self, group: str, key: str) -> dict:
        envelope = read_json(self.root / group / (identifier(key) + '.json'))
        if digest(envelope['data']) != envelope['sha256']:
            raise ValueError('Record checksum mismatch')
        return envelope['data']

    def publish(self, group: str, value: dict) -> str:
        key = value['checkpoint_id'] if group == 'nodes' else digest(value)
        path = self.root / group / (key + '.json')
        if path.exists():
            if self.record(group, key) != value:
                raise ValueError('Immutable record conflict')
        else:
            atomic_json(path, {'sha256': digest(value), 'data': value})
        return key

    def chain(self, checkpoint: str) -> list[dict]:
        seen, chain = set(), []
        while checkpoint:
            if checkpoint in seen or len(chain) >= 10000:
                raise ValueError('Invalid checkpoint ancestry')
            seen.add(checkpoint)
            node = self.record('nodes', checkpoint)
            if node.get('schema') != 'mini-checkpoint-v1':
                raise ValueError('Unsupported node schema')
            if node['checkpoint_id'] != checkpoint:
                raise ValueError('Checkpoint path/identity mismatch')
            if node['checkpoint_id'] != digest({k: v for k, v in node.items() if k != 'checkpoint_id'}):
                raise ValueError('Invalid checkpoint identity')
            chain.append(node)
            checkpoint = node['parent_checkpoint_id']
        chain.reverse()
        if any(n['base_environment_id'] != chain[0]['base_environment_id'] for n in chain):
            raise ValueError('Base environment changes within ancestry')
        return chain

    def verify(self, checkpoint: str) -> dict:
        chain = self.chain(checkpoint)
        base = self.record('bases', chain[0]['base_environment_id'])
        allowed = set()
        pack = Pack(self.root, chain[-1]['branch_id'], self.quota)
        parent_audit, parent_messages = None, []
        for node in chain:
            if node["audit"]["parent_audit_ref"] != parent_audit or node["audit"]["start_event_sequence"] != len(parent_messages) or node["agent_state"]["messages"][:len(parent_messages)] != parent_messages:
                raise ValueError("Audit ancestry mismatch")
            parent_audit, parent_messages = node["audit_ref"], node["agent_state"]["messages"]
            allowed.add(node['branch_id'])
            validate(node['agent_state'])
            for name, record in node['environment'].items():
                safe_path(name)
                if record['type'] not in ('file', 'dir', 'symlink', 'hardlink'):
                    raise ValueError('Unsupported environment entry')
                if record['type'] == 'hardlink':
                    safe_path(record['link'])
                ref = record.get('ref')
                if ref:
                    if ref['pack'] not in allowed or ref['sha256'] != record['sha256'] or ref['size'] != record['size']:
                        raise ValueError('Invalid environment dependency')
                    pack.verify(ref)
                elif record['type'] == 'file' and base['manifest'].get(name, {}).get('sha256') != record['sha256']:
                    raise ValueError('Missing file content dependency')
            if node['next_decision_cursor'] != node['agent_state']['n_calls'] or node['completed_steps'] != node['agent_state']['completed_steps']:
                raise ValueError('Node/state cursor mismatch')
            if node['agent_state_ref'] != digest(node['agent_state']) or node['environment_ref'] != digest(node['environment']):
                raise ValueError('State/environment checksum mismatch')
            if node['audit']['messages'] != node['agent_state']['messages'][node['audit']['start_event_sequence']:] or node['audit']['next_event_sequence'] != node['agent_state']['next_event_sequence']:
                raise ValueError('Audit/state sequence mismatch')
            if node['audit_ref'] != digest(node['audit']):
                raise ValueError('Audit checksum mismatch')
            if node['model_config_hash'] != digest(node['agent_state']['config']['model']):
                raise ValueError('Model config checksum mismatch')
        return {'checkpoint': checkpoint, 'nodes': len(chain), 'base': chain[0]['base_environment_id'], 'verified': True}

    def branch(self, name: str, parent: str | None = None, intervention: dict | None = None) -> dict:
        identifier(name)
        path = self.root / 'branches' / (name + '.json')
        if path.exists():
            raise ValueError('Branch already exists')
        if parent:
            self.verify(parent)
            if self.chain(parent)[-1]['agent_state']['terminal']:
                raise ValueError('Cannot fork a terminal node')
        value = {'branch_id': name, 'fork_checkpoint_id': parent, 'head_checkpoint_id': parent,
                 'intervention': intervention, 'created_at': time.time()}
        atomic_json(path, value)
        return value


class Coordinator:
    def __init__(self, store: Store, branch: str, *, every: int = 1):
        if every < 1:
            raise ValueError('Checkpoint interval must be positive')
        self.store, self.branch, self.every = store, identifier(branch), every
        self.run_id = uuid4().hex
        self.last_cursor = None
        self.parent = read_json(store.root / 'branches' / (branch + '.json'))['head_checkpoint_id']
        self.base_id = store.chain(self.parent)[-1]['base_environment_id'] if self.parent else None
        atomic_json(store.root / 'runs' / (self.run_id + '.json'), {'run_id': self.run_id, 'branch_id': self.branch, 'source_checkpoint_id': self.parent, 'started_at': time.time()})
        self.events = []
        self.stop_after = 0

    def at_boundary(self, agent: DefaultAgent, boundary: str) -> str | None:
        try:
            return self.capture(agent, boundary)
        except QuiescenceError as failure:
            if boundary == 'initial':
                raise
            event = {'boundary': boundary, 'deferred': str(failure), 'calls': agent.n_calls,
                     'completed_steps': agent._completed_steps, 'head_unchanged': self.parent}
            self.events.append(event)
            atomic_json(self.store.root / 'runs' / (self.run_id + '-deferred.json'), {'events': self.events})
            agent.logger.warning('Checkpoint deferred: task processes still running; head unchanged')
            return None

    def capture(self, agent: DefaultAgent, boundary: str) -> str | None:
        if not agent._at_decision_boundary:
            raise ValueError('Not a committed decision boundary')
        if boundary == 'after_step' and agent._completed_steps % self.every:
            return None
        cursor = (agent.n_calls, agent._completed_steps, len(agent.messages), boundary)
        if cursor == self.last_cursor:
            return None
        started = time.time()
        elapsed = max(0, started - agent._start_time)
        docker = DockerIO(agent.env)
        paused = False
        lease = self.store.root / 'leases' / (self.run_id + '.json')
        try:
            with locked(self.store.root):
                branch_path = self.store.root / 'branches' / (self.branch + '.json')
                branch = read_json(branch_path)
                if branch['head_checkpoint_id'] != self.parent:
                    raise ValueError('Branch head changed')
                state = copy.deepcopy(freeze(agent, boundary, agent._completed_steps, elapsed))
                secrets = secrets_for(agent)
                environment = docker.validate()
                if any(s in canonical(environment) for s in secrets):
                    raise ValueError('Credential detected in image configuration')
                for item in environment['image_env']:
                    from minisweagent.mini_checkpoint.agent_adapter import SECRET
                    if SECRET.search(item.split('=', 1)[0]):
                        raise ValueError('Credential-bearing container environment is unsupported')
                if self.base_id is None:
                    base_env = DockerEnvironment(**(agent.env.config.model_dump() | {'image': environment['image_id']}))
                    base_io = DockerIO(base_env)
                    try:
                        base_io.validate()
                        base_manifest = base_io.scan({}, None, secrets, self.store.quota)
                    finally:
                        base_io.close()
                    self.base_id = self.store.publish('bases', {'environment': environment, 'manifest': base_manifest})
                base = self.store.record('bases', self.base_id)
                if environment != base['environment']:
                    raise ValueError('Environment identity drift')
                previous = self.store.chain(self.parent)[-1]['environment'] if self.parent else base['manifest']
                atomic_json(lease, {'pid': os.getpid(), 'host': socket.gethostname(), 'container_id': agent.env.container_id, 'image_id': environment['image_id']})
                docker.pause()
                paused = True
                # docker top works on paused containers; no task process may appear after the first check.
                lines = docker.call('top', agent.env.container_id, '-eo', 'pid,ppid,args').strip().splitlines()
                if len(lines) != 2:
                    raise ValueError('Container process set changed during capture')
                pack = Pack(self.store.root, self.branch, self.store.quota)
                pack_before = pack.path.stat().st_size if pack.path.exists() else 0
                manifest = docker.scan(previous, pack, secrets, self.store.quota)
                docker.unpause()
                paused = False
                lease.unlink(missing_ok=True)
                audit_start = self.store.chain(self.parent)[-1]['agent_state']['next_event_sequence'] if self.parent else 0
                audit = {'messages': state['messages'][audit_start:], 'start_event_sequence': audit_start, 'next_event_sequence': state['next_event_sequence'],
                         'parent_audit_ref': self.store.chain(self.parent)[-1]['audit_ref'] if self.parent else None}
                node = {'schema': 'mini-checkpoint-v1', 'parent_checkpoint_id': self.parent, 'run_id': self.run_id,
                        'branch_id': self.branch, 'boundary': boundary, 'next_decision_cursor': agent.n_calls,
                        'completed_steps': agent._completed_steps, 'base_environment_id': self.base_id,
                        'agent_state': state, 'agent_state_ref': digest(state), 'environment': manifest,
                        'environment_ref': digest(manifest), 'audit': audit, 'audit_ref': digest(audit),
                        'harness_revision': state['revision'], 'model_config_hash': digest(state['config']['model']),
                        'capture_seconds': time.time() - started,
                        'metrics': {'pack_new_bytes': (pack.path.stat().st_size if pack.path.exists() else 0) - pack_before, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)}, 'intervention': branch['intervention']}
                node['checkpoint_id'] = digest(node)
                if any(secret in canonical(node) for secret in secrets):
                    raise ValueError('Credential detected in checkpoint metadata')
                checkpoint = self.store.publish('nodes', node)
                self.store.verify(checkpoint)
                branch['head_checkpoint_id'] = checkpoint
                atomic_json(branch_path, branch)
                self.parent, self.last_cursor = checkpoint, cursor
                self.events.append({'checkpoint': checkpoint, 'boundary': boundary, 'seconds': time.time() - started})
                if self.stop_after and boundary == "after_step" and agent._completed_steps >= self.stop_after:
                    raise BoundaryStop()
                return checkpoint
        finally:
            try:
                if paused:
                    docker.unpause()
                lease.unlink(missing_ok=True)
            finally:
                agent._start_time += time.time() - started

    def restore_agent(self, checkpoint: str, model: object, *, intervention: dict | None = None, agent_overrides: dict | None = None, environment_overrides: dict | None = None) -> DefaultAgent:
        self.store.verify(checkpoint)
        node = self.store.chain(checkpoint)[-1]
        state = node['agent_state']
        if state['terminal']:
            raise ValueError('Terminal nodes are inspect-only')
        base = self.store.record('bases', node['base_environment_id'])
        if environment_overrides and set(environment_overrides) - {'timeout'}:
            raise ValueError('Only command timeout environment interventions are currently supported')
        config = state['config']['environment'] | (environment_overrides or {}) | {'image': base['environment']['image_id']}
        validate_config(config)
        env = DockerEnvironment(**config)
        docker = DockerIO(env)
        try:
            actual = docker.validate()
            if actual != base['environment']:
                raise ValueError('Restored image/platform/network differs')
            with tempfile.TemporaryDirectory(prefix='mini-restore-') as tmp:
                previous = base['manifest']
                pack = Pack(self.store.root, self.branch, self.store.quota)
                for layer in self.store.chain(checkpoint):
                    docker.apply(previous, layer['environment'], pack, Path(tmp))
                    previous = layer['environment']
            restored = docker.scan(node['environment'], None, [], self.store.quota)
            expected = {name: {k: v for k, v in record.items() if k != 'ref'} for name, record in node['environment'].items()}
            observed = {name: {k: v for k, v in record.items() if k != 'ref'} for name, record in restored.items()}
            if observed != expected:
                differing = [n for n in set(observed) | set(expected) if observed.get(n) != expected.get(n)]
                raise ValueError('Restored filesystem verification failed: ' + repr(differing[:10]))
            agent = DefaultAgent(model, env, **(state['config']['agent'] | (agent_overrides or {})))
            agent.config.output_path = self.store.root / 'runs' / (self.run_id + '.traj.json')
            restore(agent, state, intervention)
            agent._checkpoint_coordinator = self
            return agent
        except BaseException:
            docker.close()
            raise
