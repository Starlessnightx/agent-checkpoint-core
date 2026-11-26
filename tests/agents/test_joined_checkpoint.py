import io
import json
import os
from pathlib import Path

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.mini_checkpoint import Coordinator, Store
from minisweagent.mini_checkpoint.environment import DockerIO, safe_path
from minisweagent.mini_checkpoint.storage import Pack, atomic_json, read_json
from minisweagent.models.test_models import DeterministicModel, make_output


def test_pack_integrity_quotas_and_paths(tmp_path):
    pack = Pack(tmp_path, 'branch', 100)
    ref = pack.add(io.BytesIO(b'hello'), 5, [])
    assert pack.add(io.BytesIO(b'hello'), 5, []) == ref
    assert pack.path.stat().st_size == 5
    pack.verify(ref)
    with pytest.raises(ValueError, match='quota'):
        pack.add(io.BytesIO(b'x' * 101), 101, [])
    with pytest.raises(ValueError, match='Credential'):
        pack.add(io.BytesIO(b'secret-value'), 12, [b'secret-value'])
    pack.path.write_bytes(b'he')
    with pytest.raises(ValueError, match='Truncated'):
        pack.verify(ref)
    for name in ('../escape', '/absolute', 'a/../../b'):
        with pytest.raises(ValueError, match='Unsafe'):
            safe_path(name)


@pytest.mark.skipif(not os.getenv('MINI_CHECKPOINT_DOCKER_IMAGE'), reason='Requires explicit Docker integration image')
def test_source_off_restore_fork_and_rejections(tmp_path):
    image = os.environ['MINI_CHECKPOINT_DOCKER_IMAGE']
    outputs = [make_output('create', [{'command': "mkdir -p /app/cp-test; printf before > /app/cp-test/file; chmod 640 /app/cp-test/file; ln -s file /app/cp-test/link"}], 0.1),
               make_output('change', [{'command': "printf after > /app/cp-test/file; rm /app/cp-test/link; printf child > /app/cp-test/child"}], 0.1),
               make_output('finish', [{'command': 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'}], 0.1)]
    def model():
        return DeterministicModel(outputs=outputs)
    store = Store(tmp_path / 'store')
    store.branch('baseline')
    coordinator = Coordinator(store, 'baseline')
    env = DockerEnvironment(image=image, cwd='/app')
    docker = DockerIO(env)
    agent = DefaultAgent(model(), env, system_template='system', instance_template='{{ task }}', cost_limit=0)
    agent._checkpoint_coordinator = coordinator
    restored_envs = []
    try:
        assert agent.run('task')['exit_status'] == 'Submitted'
        checkpoint = next(e['checkpoint'] for e in coordinator.events if e['boundary'] == 'after_step')
        terminal = coordinator.parent
        docker.close()
        assert env.container_id is None
        store.verify(checkpoint)
        store.branch('a', checkpoint)
        store.branch('b', checkpoint)
        a = Coordinator(store, 'a').restore_agent(checkpoint, model())
        restored_envs.append(a.env)
        b = Coordinator(store, 'b').restore_agent(checkpoint, model())
        restored_envs.append(b.env)
        assert a.messages == b.messages
        assert a.cost == b.cost == 0.1
        assert a.n_calls == b.n_calls == 1
        assert a.env.container_id != b.env.container_id
        assert a.env.execute({'command': 'cat /app/cp-test/file; readlink /app/cp-test/link; stat -c %a /app/cp-test/file'})['output'] == 'beforefile\n640\n'
        a.env.execute({'command': 'printf isolated > /app/cp-test/file'})
        assert b.env.execute({'command': 'cat /app/cp-test/file'})['output'] == 'before'
        assert b.continue_run()['exit_status'] == 'Submitted'
        assert b.n_calls == 3
        assert b.env.execute({'command': 'cat /app/cp-test/file; test ! -e /app/cp-test/link'})['output'] == 'after'
        # Branch of branch restores only its own ancestors.
        b_steps = [e['checkpoint'] for e in b._checkpoint_coordinator.events if e['boundary'] == 'after_step']
        store.branch('grandchild', b_steps[-1])
        c = Coordinator(store, 'grandchild').restore_agent(b_steps[-1], model())
        restored_envs.append(c.env)
        assert c.env.execute({'command': 'cat /app/cp-test/child'})['output'] == 'child'
        # A terminal node cannot silently lose its exit marker.
        with pytest.raises(ValueError, match='terminal'):
            store.branch('terminal', terminal)
        # Failed capture does not advance the old head.
        head = read_json(store.root / 'branches/a.json')['head_checkpoint_id']
        a.env.execute({'command': 'sleep 120 >/dev/null 2>&1 &'})
        with pytest.raises(ValueError, match='processes'):
            a._checkpoint_coordinator.capture(a, 'after_step')
        assert read_json(store.root / 'branches/a.json')['head_checkpoint_id'] == head
        # A missing ancestor must be rejected before allocating a new container.
        parent = store.chain(checkpoint)[0]
        path = store.root / 'nodes' / (parent['checkpoint_id'] + '.json')
        path.rename(path.with_suffix('.missing'))
        with pytest.raises(FileNotFoundError):
            store.verify(checkpoint)
    finally:
        docker.close()
        for item in restored_envs:
            DockerIO(item).close()


@pytest.mark.skipif(not os.getenv('MINI_CHECKPOINT_DOCKER_IMAGE'), reason='Requires explicit Docker integration image')
def test_new_process_resume_and_export(tmp_path):
    import subprocess
    import sys
    import yaml
    settings = {
        'agent': {'system_template': 'system', 'instance_template': '{{ task }}', 'cost_limit': 0},
        'model': {'model_class': 'minisweagent.models.test_models.DeterministicModel', 'outputs': [
            make_output('write', [{'command': 'printf persisted > /app/persisted'}], 0.1),
            make_output('read', [{'command': 'test "$(cat /app/persisted)" = persisted && printf next > /app/next'}], 0.1),
            make_output('submit', [{'command': 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'}], 0.1)]},
        'environment': {'image': os.environ['MINI_CHECKPOINT_DOCKER_IMAGE'], 'cwd': '/app'},
    }
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(settings))
    task = tmp_path / 'task.txt'
    task.write_text('task')
    store = tmp_path / 'store'
    command = [sys.executable, '-m', 'minisweagent.mini_checkpoint.cli']
    first = subprocess.run([*command, 'run', '--task', str(task), '--config', str(config), '--store', str(store), '--stop-after', '1'], capture_output=True, text=True, check=True)
    checkpoint = json.loads(first.stdout.splitlines()[-1])['stopped_at_boundary']
    # run's finally has synchronously deleted its source container before this new process starts.
    resumed = subprocess.run([*command, 'resume', '--store', str(store), '--checkpoint', checkpoint, '--new-branch', 'continued'], capture_output=True, text=True, check=True)
    result = json.loads(resumed.stdout.splitlines()[-1])
    assert result['result']['exit_status'] == 'Submitted'
    storage = Store(store)
    terminal = storage.chain(result['head'])[-1]
    assert terminal['agent_state']['n_calls'] == 3
    assert terminal['agent_state']['cost'] == pytest.approx(0.3)
    assert terminal['environment']['app/next']['sha256']
    exported = tmp_path / 'export'
    subprocess.run([*command, 'export', '--store', str(store), '--checkpoint', checkpoint, '--output', str(exported)], check=True, capture_output=True)
    assert Store(exported).verify(checkpoint)['verified']
    assert len(list((exported / 'nodes').glob('*.json'))) == 2


def test_state_contract_budget_errors_configuration_and_global_stats(tmp_path):
    import time
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.mini_checkpoint.agent_adapter import freeze, restore
    from minisweagent.models import GLOBAL_MODEL_STATS
    config = {'system_template': 'system', 'instance_template': '{{ task }}', 'cost_limit': 7, 'step_limit': 20}
    outputs = [make_output('later', [{'command': 'echo later'}], 0.25)]
    source = DefaultAgent(DeterministicModel(outputs=outputs), LocalEnvironment(cwd=str(tmp_path)), **config)
    source.messages = [{'role': 'system', 'content': 'rendered'}, {'role': 'user', 'content': 'original task'}]
    source.extra_template_vars = {'task': 'original task', 'custom': 42}
    source.n_calls, source.cost, source.n_consecutive_format_errors = 5, 2.5, 2
    state = freeze(source, 'after_step', 3, 12.5)
    target = DefaultAgent(DeterministicModel(outputs=outputs), LocalEnvironment(cwd=str(tmp_path)), **config)
    stats = (GLOBAL_MODEL_STATS.cost, GLOBAL_MODEL_STATS.n_calls)
    restore(target, state)
    assert target.messages == source.messages
    assert target.extra_template_vars == source.extra_template_vars
    assert (target.n_calls, target.cost, target.n_consecutive_format_errors, target._completed_steps) == (5, 2.5, 2, 3)
    assert time.time() - target._start_time == pytest.approx(12.5, abs=0.1)
    assert stats == (GLOBAL_MODEL_STATS.cost, GLOBAL_MODEL_STATS.n_calls)
    target.config.cost_limit = 99
    with pytest.raises(ValueError, match='drift'):
        restore(target, state)
    bad = state | {'cost': float('nan')}
    with pytest.raises(ValueError, match='budget'):
        restore(target, bad)


def test_credential_variable_name_is_not_a_secret(tmp_path):
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.mini_checkpoint.agent_adapter import freeze, secrets_for
    from minisweagent.mini_checkpoint.model import HTTPChatModel
    model = HTTPChatModel(model_name='example', model_kwargs={'api_base': 'https://example.invalid/v1', 'api_key_env': 'MODEL_API_KEY'})
    agent = DefaultAgent(model, LocalEnvironment(cwd=str(tmp_path)), system_template='system', instance_template='task')
    agent.messages = [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'task'}]
    assert b'MODEL_API_KEY' not in secrets_for(agent)
    assert freeze(agent, 'initial', 0, 0)['config']['model']['config']['model_kwargs']['api_key_env'] == 'MODEL_API_KEY'


@pytest.mark.skipif(not os.getenv('MINI_CHECKPOINT_DOCKER_IMAGE'), reason='Requires explicit Docker integration image')
def test_killed_capture_recover_and_no_head_publication(tmp_path):
    import signal
    import subprocess
    import sys
    import time
    import yaml
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({
        'agent': {'system_template': 'system', 'instance_template': '{{ task }}'},
        'model': {'model_class': 'minisweagent.models.test_models.DeterministicModel', 'outputs': []},
        'environment': {'image': os.environ['MINI_CHECKPOINT_DOCKER_IMAGE'], 'cwd': '/app'}}))
    task = tmp_path / 'task.txt'
    task.write_text('task')
    store = tmp_path / 'store'
    command = [sys.executable, '-m', 'minisweagent.mini_checkpoint.cli']
    with (tmp_path / 'child.log').open('w') as logs:
        process = subprocess.Popen([*command, 'run', '--task', str(task), '--config', str(config), '--store', str(store)], stdout=logs, stderr=logs)
        container = None
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                leases = list((store / 'leases').glob('*.json'))
                if leases:
                    value = read_json(leases[0])
                    info = subprocess.run(['docker', 'inspect', value['container_id']], capture_output=True, text=True, check=True)
                    if json.loads(info.stdout)[0]['State']['Paused']:
                        container = value['container_id']
                        break
                assert process.poll() is None
                time.sleep(0.1)
            assert container is not None
            os.kill(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
            assert read_json(store / 'branches/baseline.json')['head_checkpoint_id'] is None
            subprocess.run([*command, 'recover', '--store', str(store)], capture_output=True, check=True)
            info = json.loads(subprocess.run(['docker', 'inspect', container], capture_output=True, text=True, check=True).stdout)[0]
            assert not info['State']['Paused']
            assert not list((store / 'leases').glob('*.json'))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if container:
                subprocess.run(['docker', 'rm', '-f', container], capture_output=True)


@pytest.mark.skipif(not os.getenv('MINI_CHECKPOINT_DOCKER_IMAGE'), reason='Requires explicit Docker integration image')
def test_quota_timeout_process_and_mount_rejection(tmp_path):
    from minisweagent.mini_checkpoint.environment import validate_config
    image = os.environ['MINI_CHECKPOINT_DOCKER_IMAGE']
    for options in (['--privileged'], ['-v', '/:/host'], ['--mount=type=bind,source=/,target=/host']):
        with pytest.raises(ValueError, match='Unsupported Docker'):
            validate_config({'run_args': options})
    store = Store(tmp_path / 'store', quota=1)
    store.branch('negative')
    coordinator = Coordinator(store, 'negative')
    env = DockerEnvironment(image=image, cwd='/app')
    docker = DockerIO(env)
    agent = DefaultAgent(DeterministicModel(outputs=[]), env, system_template='system', instance_template='task')
    agent.messages = [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'task'}]
    agent._at_decision_boundary = True
    try:
        with pytest.raises(ValueError, match='quota'):
            coordinator.capture(agent, 'initial')
        assert read_json(store.root / 'branches/negative.json')['head_checkpoint_id'] is None
        assert not docker.inspect()['State']['Paused']
        env.execute({'command': 'sleep 120 & wait'}, timeout=1)
        with pytest.raises(ValueError, match='processes'):
            docker.validate()
        assert coordinator.at_boundary(agent, 'after_step') is None
        assert coordinator.events[-1]['head_unchanged'] is None
        assert read_json(store.root / 'branches/negative.json')['head_checkpoint_id'] is None
    finally:
        docker.close()


def test_joined_trajectory_redacts_config_and_rejects_secret_output(tmp_path):
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.mini_checkpoint.model import HTTPChatModel
    secret = 'fake-test-credential-never-send'
    model = HTTPChatModel(model_name='example', model_kwargs={'api_key': secret, 'api_base': 'https://example.invalid/v1'})
    store = Store(tmp_path / 'store')
    store.branch('offline')
    agent = DefaultAgent(model, LocalEnvironment(cwd=str(tmp_path)), system_template='system', instance_template='task')
    agent._checkpoint_coordinator = Coordinator(store, 'offline')
    agent.messages = [{'role': 'user', 'content': 'safe'}]
    target = tmp_path / 'trajectory.json'
    agent.save(target)
    assert secret not in target.read_text()
    agent.messages.append({'role': 'user', 'content': secret})
    with pytest.raises(ValueError, match='Credential'):
        agent.save(target)
    assert secret not in target.read_text()


@pytest.mark.skipif(not os.getenv('MINI_CHECKPOINT_DOCKER_IMAGE'), reason='Requires explicit Docker integration image')
def test_large_metadata_layer_and_hardlink_restore(tmp_path):
    image = os.environ['MINI_CHECKPOINT_DOCKER_IMAGE']
    command = """python3 - <<'PY'
from pathlib import Path
import os
root=Path('/app/large-layer'); root.mkdir()
for i in range(700): (root / (str(i).zfill(4) + 'x'*70)).touch()
(root/'content').write_text('hardlinked')
os.link(root/'content',root/'hardlink')
PY"""
    outputs = [make_output('many files', [{'command': command}], 0.1),
               make_output('submit', [{'command': 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'}], 0.1)]
    store = Store(tmp_path / 'store')
    store.branch('source')
    coordinator = Coordinator(store, 'source')
    env = DockerEnvironment(image=image, cwd='/app')
    restored = None
    try:
        agent = DefaultAgent(DeterministicModel(outputs=outputs), env, system_template='system', instance_template='task', cost_limit=0)
        agent._checkpoint_coordinator = coordinator
        assert agent.run()['exit_status'] == 'Submitted'
        checkpoint = next(e['checkpoint'] for e in coordinator.events if e['boundary'] == 'after_step')
        DockerIO(env).close()
        store.branch('restored', checkpoint)
        restored = Coordinator(store, 'restored').restore_agent(checkpoint, DeterministicModel(outputs=outputs))
        assert restored.env.execute({'command': 'find /app/large-layer -type f | wc -l'})['output'].strip() == '702'
        assert restored.env.execute({'command': 'test /app/large-layer/content -ef /app/large-layer/hardlink && cat /app/large-layer/hardlink'})['output'] == 'hardlinked'
    finally:
        DockerIO(env).close()
        if restored:
            DockerIO(restored.env).close()


@pytest.mark.skipif(not os.getenv('MINI_CHECKPOINT_DOCKER_IMAGE'), reason='Requires explicit Docker integration image')
def test_same_size_mtime_overwrite_preserves_parent_and_hardlink(tmp_path):
    outputs = [
        make_output('create', [{'command': "mkdir /app/inplace; printf AAAA > /app/inplace/file; ln /app/inplace/file /app/inplace/hard; touch -t 202001010000 /app/inplace/file /app/inplace"}], 0.1),
        make_output('overwrite', [{'command': "printf BBBB > /app/inplace/file; touch -t 202001010000 /app/inplace/file /app/inplace"}], 0.1),
        make_output('submit', [{'command': 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'}], 0.1),
    ]
    store = Store(tmp_path / 'store')
    store.branch('source')
    coordinator = Coordinator(store, 'source')
    env = DockerEnvironment(image=os.environ['MINI_CHECKPOINT_DOCKER_IMAGE'], cwd='/app')
    restored = None
    try:
        agent = DefaultAgent(DeterministicModel(outputs=outputs), env, system_template='system', instance_template='task', cost_limit=0)
        agent._checkpoint_coordinator = coordinator
        assert agent.run()['exit_status'] == 'Submitted'
        checkpoint = [e['checkpoint'] for e in coordinator.events if e['boundary'] == 'after_step'][-1]
        DockerIO(env).close()
        store.branch('restore', checkpoint)
        restored = Coordinator(store, 'restore').restore_agent(checkpoint, DeterministicModel(outputs=outputs))
        assert restored.env.execute({'command': 'test /app/inplace/file -ef /app/inplace/hard && cat /app/inplace/hard'})['output'] == 'BBBB'
        assert restored.env.execute({'command': 'stat -c %Y /app/inplace /app/inplace/file'})['output'] == '1577836800\n1577836800\n'
    finally:
        DockerIO(env).close()
        if restored:
            DockerIO(restored.env).close()
