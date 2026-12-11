import json
from pathlib import Path

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.mini_checkpoint.agent_adapter import freeze
from minisweagent.mini_checkpoint.repository import Repository, Conflict, InjectedCrash
from minisweagent.mini_checkpoint.storage import digest
from minisweagent.models.test_models import DeterministicModel


@pytest.fixture
def tree(tmp_path):
    repo = Repository(tmp_path / 'tree')
    agent = DefaultAgent(DeterministicModel(outputs=[]), LocalEnvironment(cwd=str(tmp_path)), system_template='system', instance_template='task')
    agent.messages = [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'task'}]
    state = freeze(agent, 'initial', 0, 0)
    revision = repo.create_revision(state['revision'])
    task = repo.create_task('task', 'v1', digest('task'), digest('verifier'))
    spec = dict(task_ids=[task], source_checkpoint_ids=[], baseline_revision_id=revision, candidate_revision_id=revision, intervention_ids=[], model={'name': 'deterministic'}, budget_policy='inherited', repetitions=1, random_settings={}, verifier_digest=digest('verifier'), metrics=['calls','score'])
    batch = repo.create_batch('batch', spec)
    branch = repo.fork(None, 'baseline', batch, task)
    run = repo.start_run(branch, revision, digest(state['config']))
    base = repo.create_base({'platform': 'test', 'image_id': 'fixed'}, {})
    repo.append_events(run['id'], run['owner_token'], state['messages'], inherited_cursor=0)
    return repo, state, revision, task, batch, branch, run, base, spec


def publish(tree, crash_at=None, operation_id=None):
    repo, state, revision, task, batch, branch, run, base, spec = tree
    op = repo.begin_operation(run['id'], run['owner_token'], run['fencing_token'], digest(state), operation_id)
    if op['status'] == 'committed':
        return op['checkpoint_id'], op
    repo.payloads.stage(op['id'])
    return repo.publish_snapshot(run['id'], run['owner_token'], run['fencing_token'], op, state, base, {'changes': {}, 'deletions': []}, crash_at=crash_at), op


def test_publish_hydration_paging_and_identity(tree):
    repo, state, revision, task, batch, branch, run, base, spec = tree
    checkpoint, op = publish(tree)
    assert repo.load_agent(checkpoint) == state
    assert repo.get_branch(branch)['generation'] == 1
    assert repo.resolve_restore_plan(checkpoint, verify=True)['verified']
    assert [e['message'] for e in repo.logical_events(checkpoint)['items']] == state['messages']
    assert repo.list_events(run['id'], after_seq=0)['items'][0]['id'] == run['id'] + ':1'
    assert publish(tree, operation_id=op['id'])[0] == checkpoint
    other_batch = repo.create_batch('same name allowed', spec)
    other = repo.fork(checkpoint, 'same display name', other_batch, task)
    assert other != branch
    assert repo.get_branch(other)['head_checkpoint_id'] == checkpoint
    with pytest.raises(Conflict, match='frozen'):
        repo.update_batch(batch, spec)
    for index in range(3):
        repo.create_batch('page', spec)
    one = repo.list_batches(limit=2)
    two = repo.list_batches(cursor=one['next_cursor'], limit=2)
    assert not ({x['id'] for x in one['items']} & {x['id'] for x in two['items']})
    with repo.catalog.connect() as db:
        assert not db.execute('PRAGMA foreign_key_check').fetchall()


@pytest.mark.parametrize(('crash_at',), [('before_publish',), ('after_publish',), ('before_commit',), ('inside_commit',), ('after_commit',)])
def test_crash_points_preserve_head(tree, crash_at):
    repo, state, revision, task, batch, branch, run, base, spec = tree
    with pytest.raises(InjectedCrash):
        publish(tree, crash_at)
    head = repo.get_branch(branch)['head_checkpoint_id']
    if crash_at == 'after_commit':
        assert head is not None
        assert repo.load_agent(head) == state
    else:
        assert head is None


def test_fencing_cancellation_and_reconcile(tree):
    repo, state, revision, task, batch, branch, run, base, spec = tree
    with pytest.raises(Conflict, match='active writer'):
        repo.start_run(branch, revision, digest(state['config']))
    # Real stale metadata, not a patched clock or database mock.
    with repo.catalog.transaction() as db:
        db.execute('UPDATE runs SET heartbeat_at=0 WHERE id=?', (run['id'],))
    assert repo.reconcile(verify_payloads=False)['lost_runs'] == [run['id']]
    replacement = repo.start_run(branch, revision, digest(state['config']), tail_policy='discard-in-isolated-clone')
    assert replacement['fencing_token'] > run['fencing_token']
    with pytest.raises(Conflict, match='Stale'):
        repo.begin_operation(run['id'], run['owner_token'], run['fencing_token'], 'stale')
    repo.cancel_run(replacement['id'])
    with pytest.raises(Conflict, match='cancelled'):
        repo.heartbeat(replacement['id'], replacement['owner_token'], replacement['fencing_token'])
    assert repo.get_branch(branch)['head_checkpoint_id'] is None


def test_cancel_before_commit_and_orphan_gc(tree):
    from minisweagent.mini_checkpoint.storage import read_json
    repo, state, revision, task, batch, branch, run, base, spec = tree
    with pytest.raises(InjectedCrash):
        publish(tree, 'after_publish')
    with repo.catalog.connect() as db:
        op = dict(db.execute('SELECT * FROM operations').fetchone())
    publication = read_json(repo.root / op['staging_path'] / 'publication.json')
    manifest = read_json(repo.root / 'checkpoints' / publication['checkpoint_id'] / 'manifest.json')
    assert not repo.gc(0)['orphan_paths']  # active publisher must not lose its just-published files
    repo.cancel_run(run['id'])
    with pytest.raises(Conflict, match='cancelled'):
        repo.commit_checkpoint(op['id'], run['owner_token'], run['fencing_token'], manifest, publication['artifacts'], {})
    assert repo.get_branch(branch)['head_checkpoint_id'] is None
    assert repo.reconcile(verify_payloads=False)['aborted_operations'] == [op['id']]
    assert repo.gc(0, dry_run=False)['orphan_paths']
    assert not (repo.root / 'checkpoints' / publication['checkpoint_id']).exists()


def test_backup_and_corruption_no_fallback(tree, tmp_path):
    from minisweagent.mini_checkpoint.repository import Unavailable
    repo, state, revision, task, batch, branch, run, base, spec = tree
    checkpoint, _ = publish(tree)
    repo.backup(tmp_path / 'backup')
    backup = Repository(tmp_path / 'backup')
    assert backup.load_agent(checkpoint) == state
    assert backup.get_run(run['id'])['status'] == 'lost'
    assert backup.get_branch(branch)['active_run_id'] is None
    (backup.root / 'checkpoints' / checkpoint / 'agent.json').write_text('{}')
    with pytest.raises(Unavailable):
        backup.resolve_restore_plan(checkpoint, verify=True)
    assert backup.get_checkpoint(checkpoint)['availability'] == 'corrupt'
    assert repo.get_checkpoint(checkpoint)['availability'] == 'local'
    assert repo.load_agent(checkpoint) == state


def test_retention_and_audit_archive(tree):
    repo, state, revision, task, batch, branch, run, base, spec = tree
    checkpoint, _ = publish(tree)
    repo.finish_run(run['id'], run['owner_token'], run['fencing_token'], 'completed')
    pin = repo.pin('checkpoint', checkpoint, 'important source')
    repo.retire_branch(branch)
    with pytest.raises(ValueError, match='retained'):
        repo.archive_unretained(checkpoint)
    repo.unpin(pin)
    assert repo.archive_unretained(checkpoint)['audit_retained']
    assert repo.get_checkpoint(checkpoint)['availability'] == 'unavailable'
    assert [e['message'] for e in repo.logical_events(checkpoint)['items']] == state['messages']
    assert repo.gc(0, dry_run=False)['registered_history_deleted'] is False


def test_actual_read_only_http_and_bounded_paging(tree, tmp_path):
    import threading
    import urllib.request
    import urllib.error
    from minisweagent.mini_checkpoint.server import make_server
    repo, state, revision, task, batch, branch, run, base, spec = tree
    checkpoint, _ = publish(tree)
    evolution = tmp_path / 'evolution.json'
    evolution.write_text(json.dumps({'version': 1, 'rounds': [{
        'id': 'round-1', 'number': 1, 'components': [{
            'id': 'evaluator', 'input': {'checkpoint_id': checkpoint, 'api_key': 'redact-me'},
            'output': {'reward': 0},
        }],
    }]}))
    server = make_server(repo, port=0, evolution=evolution)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f'http://127.0.0.1:{server.server_port}'
    try:
        value = json.loads(urllib.request.urlopen(base_url + f'/runs/{run["id"]}').read())
        assert 'owner_token' not in value
        value = json.loads(urllib.request.urlopen(base_url + f'/checkpoints/{checkpoint}/events?limit=1').read())
        assert len(value['items']) == 1
        with urllib.request.urlopen(base_url + '/monitor') as page:
            assert page.headers.get_content_type() == 'text/html'
            assert '训练观测台' in page.read().decode()
        monitor = json.loads(urllib.request.urlopen(base_url + f'/monitor/state?task_id={task}').read())
        assert monitor['checkpoints'][0]['id'] == checkpoint
        assert monitor['runs'][0]['id'] == run['id']
        assert 'owner_token' not in monitor['runs'][0]
        assert monitor['evolution']['rounds'][0]['components'][0]['input'] == {'checkpoint_id': checkpoint}
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(base_url + '/fork', data=b'{}'))
        assert error.value.code == 405
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.skipif(not __import__('os').getenv('MINI_CHECKPOINT_DOCKER_IMAGE'), reason='Explicit Docker image required')
def test_docker_tree_forks_budget_and_export(tmp_path):
    import os
    from minisweagent.environments.docker import DockerEnvironment
    from minisweagent.mini_checkpoint.agent_adapter import effective_config
    from minisweagent.mini_checkpoint.tree_cli import batch_spec, revision_manifest
    from minisweagent.mini_checkpoint.tree_coordinator import TreeCoordinator
    from minisweagent.models.test_models import make_output
    outputs = [make_output('one', [{'command': 'printf one > /app/tree-state'}]), make_output('two', [{'command': 'printf two >> /app/tree-state'}]), make_output('submit', [{'command': 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'}])]
    repo = Repository(tmp_path / 'store')
    env = DockerEnvironment(image=os.environ['MINI_CHECKPOINT_DOCKER_IMAGE'], cwd='/app')
    handles = []
    try:
        agent = DefaultAgent(DeterministicModel(outputs=outputs), env, system_template='system', instance_template='{{ task }}', cost_limit=0)
        config = effective_config(agent)
        rev = repo.create_revision(revision_manifest(config))
        task = repo.create_task('scripted', 'v1', digest('task'), digest('verifier'))
        batch = repo.create_batch('source', batch_spec(task, rev, config))
        branch = repo.fork(None, 'same display name', batch, task)
        run = repo.start_run(branch, rev, digest(config))
        coordinator = TreeCoordinator(repo, run)
        handles.append(coordinator)
        coordinator.own_environment(env)
        agent._checkpoint_coordinator = coordinator
        agent.config.output_path = repo.root / 'runs' / run['id'] / 'trajectory.json'
        assert agent.run('task')['exit_status'] == 'Submitted'
        checkpoint = next(r['id'] for r in repo.ancestors(coordinator.parent) if r['decision_cursor'] == 1 and r['boundary_kind'] == 'after_step')
        original_head = coordinator.parent
        coordinator.close('completed')
        handles.remove(coordinator)
        assert env.container_id is None
        change = repo.create_intervention(rev, rev, {'config.agent.cost_limit': {'before': 0.0, 'after': 1.0}}, 'budget experiment')
        design = batch_spec(task, rev, config, source=checkpoint, intervention=change)
        batch2 = repo.create_batch('experiment', design)
        branches = [repo.fork(checkpoint, 'duplicate name', batch2, task) for _ in range(3)]
        controls = []
        for key in branches[:2]:
            attempt = repo.start_run(key, rev, digest(config))
            adapter = TreeCoordinator(repo, attempt)
            handles.append(adapter)
            restored = adapter.restore_agent(DeterministicModel(outputs=outputs))
            controls.append((adapter, restored, attempt))
        assert controls[0][1].messages == controls[1][1].messages
        assert controls[0][1].n_calls == controls[1][1].n_calls == 1
        a, b = controls[0][1], controls[1][1]
        a.env.execute({'command': 'printf private > /app/tree-state'})
        assert b.env.execute({'command': 'cat /app/tree-state'})['output'] == 'one'
        stamp = repo.environment(checkpoint)['app/tree-state']['mtime']
        a.env.execute({'command': f"printf one > /app/tree-state; touch -d '@{stamp}' /app/tree-state"})
        for adapter, restored, attempt in controls:
            assert restored.continue_run()['exit_status'] == 'Submitted'
            assert restored.env.execute({'command': 'cat /app/tree-state'})['output'] == 'onetwo'
            assert repo.get_run(attempt['id'])['metrics']['continuation_calls'] == 2
            assert repo.get_run(attempt['id'])['metrics']['inherited_calls'] == 1
            adapter.close('completed')
            handles.remove(adapter)
        traces = [[json.loads(line) for line in (repo.root / 'runs' / v[2]['id'] / 'lifecycle.jsonl').read_text().splitlines() if json.loads(line)['kind'] == 'agent_model_request'] for v in controls]
        assert traces[0][0]['input_sha256'] == traces[1][0]['input_sha256']
        candidate_config = json.loads(json.dumps(config))
        candidate_config['agent']['cost_limit'] = 1.0
        candidate_run = repo.start_run(branches[2], rev, digest(candidate_config), intervention_id=change)
        candidate = TreeCoordinator(repo, candidate_run)
        handles.append(candidate)
        restored = candidate.restore_agent(DeterministicModel(outputs=outputs), agent_overrides={'cost_limit': 1.0})
        assert restored.continue_run()['exit_status'] == 'LimitsExceeded'
        candidate.close('completed')
        handles.remove(candidate)
        assert repo.get_run(candidate_run['id'])['metrics']['continuation_calls'] == 0
        pair = repo.comparison_pair(batch2, checkpoint, 0, controls[0][2]['id'], candidate_run['id'])
        assert pair
        assert repo.compare_runs(controls[0][2]['id'], candidate_run['id'])['source_checkpoint_id'] == checkpoint
        repo.evaluate(controls[0][2]['id'], digest('verifier'), 'completed', {'score': 1}, checkpoint_id=controls[0][0].parent)
        assert repo.compare_runs(controls[0][2]['id'], candidate_run['id'])['runs'][0]['evaluations'][0]['score']['score'] == 1
        assert repo.get_branch(branch)['head_checkpoint_id'] == original_head
        exported = tmp_path / 'export'
        repo.backup(exported, checkpoint_id=checkpoint)
        other = Repository(exported)
        assert other.load_agent(checkpoint) == repo.load_agent(checkpoint)
        spec3 = batch_spec(task, rev, config, source=checkpoint)
        batch3 = other.create_batch('export-restore', spec3)
        fork3 = other.fork(checkpoint, 'restored', batch3, task)
        run3 = other.start_run(fork3, rev, digest(config))
        adapter3 = TreeCoordinator(other, run3)
        handles.append(adapter3)
        agent3 = adapter3.restore_agent(DeterministicModel(outputs=outputs))
        assert agent3.env.execute({'command': 'cat /app/tree-state'})['output'] == 'one'
        adapter3.close('completed')
        handles.remove(adapter3)
        events = repo.logical_events(controls[0][0].parent, limit=200)['items']
        assert len({value['id'] for value in events}) == len(events)
    finally:
        for adapter in handles:
            adapter.close('failed')
        from minisweagent.mini_checkpoint.environment import DockerIO
        DockerIO(env).close()


def test_concurrent_connections_only_one_writer(tree):
    import concurrent.futures
    import threading
    repo, state, revision, task, batch, branch, run, base, spec = tree
    publish(tree)
    repo.finish_run(run['id'], run['owner_token'], run['fencing_token'], 'completed')
    barrier = threading.Barrier(2)
    def contender():
        barrier.wait()
        try:
            return repo.start_run(branch, revision, digest(state['config']))
        except Conflict:
            return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(contender) for _ in range(2)]
        results = [f.result() for f in futures]
    assert len([r for r in results if r]) == 1
    winner = next(r for r in results if r)
    repo.finish_run(winner['id'], winner['owner_token'], winner['fencing_token'], 'completed')


def test_migration_and_immutable_metadata(tree):
    import sqlite3
    repo, state, revision, task, batch, branch, run, base, spec = tree
    with repo.catalog.connect() as db:
        db.execute('PRAGMA user_version=1')
    repo = Repository(repo.root)
    with repo.catalog.connect() as db:
        assert db.execute('PRAGMA user_version').fetchone()[0] == 2
        with pytest.raises(sqlite3.IntegrityError, match='immutable'):
            db.execute('UPDATE tasks SET instance_key=? WHERE id=?', ('changed', task))
        with pytest.raises(sqlite3.IntegrityError, match='frozen'):
            db.execute("UPDATE batches SET design_status='draft' WHERE id=?", (batch,))


def test_no_duplicate_fork_checkpoint_or_secret_metadata(tree):
    repo, state, revision, task, batch, branch, run, base, spec = tree
    checkpoint, _ = publish(tree)
    op = repo.begin_operation(run['id'], run['owner_token'], run['fencing_token'], 'duplicate')
    repo.payloads.stage(op['id'])
    with pytest.raises(Conflict, match='No new'):
        repo.publish_snapshot(run['id'], run['owner_token'], run['fencing_token'], op, state, base, {'changes':{},'deletions':[]})
    assert repo.get_branch(branch)['head_checkpoint_id'] == checkpoint
    with pytest.raises(ValueError, match='Secret'):
        repo.create_batch('bad', spec | {'model': {'api_key': 'do-not-save'}})
    with pytest.raises(ValueError, match='safety'):
        repo.create_intervention(revision, revision, {'config.model.config.model_kwargs.api_base': {'before':'a','after':'b'}}, 'bad')
