"""Real Harbor lifecycle tests: no mocked agents, environments, or verifier."""
import json
import os
from pathlib import Path

import pytest
import yaml

from minisweagent.mini_checkpoint.harbor_runner import directory_digest, run
from minisweagent.mini_checkpoint.repository import Repository
from minisweagent.models.test_models import make_output


def test_task_digest_covers_verifier_and_excludes_caches(tmp_path):
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/test.sh').write_text('echo first')
    first = directory_digest(tmp_path, ('tests',))
    (tmp_path / 'tests/__pycache__').mkdir()
    (tmp_path / 'tests/__pycache__/test.pyc').write_bytes(b'cache')
    assert directory_digest(tmp_path, ('tests',)) == first
    (tmp_path / 'tests/test.sh').write_text('echo changed')
    assert directory_digest(tmp_path, ('tests',)) != first


@pytest.mark.skipif(not os.getenv('MINI_CHECKPOINT_DOCKER_IMAGE'), reason='Explicit Docker image required')
@pytest.mark.parametrize(('artifact',), [('/app/',), ('/root/results/result.csv',), ('/results',), ('/workspace/output/result.csv',)])
def test_harbor_executes_verifies_and_regrades_checkpoint(tmp_path, artifact):
    pytest.importorskip('harbor')
    image = os.environ['MINI_CHECKPOINT_DOCKER_IMAGE']
    task = tmp_path / 'task'
    (task / 'environment').mkdir(parents=True)
    (task / 'tests').mkdir()
    result_file = artifact.rstrip('/') + '/result' if artifact in {'/app/', '/results'} else artifact
    (task / 'instruction.md').write_text(f'Write answer to {result_file} and submit.')
    (task / 'environment/Dockerfile').write_text(f'FROM {image}\n')
    (task / 'tests/Dockerfile').write_text(f'FROM {image}\nCOPY . /tests/\nRUN mkdir -p /root/results\n')
    (task / 'tests/test.sh').write_text(f'''#!/bin/bash
mkdir -p /logs/verifier
if [ "$(cat {result_file})" = answer ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
''')
    (task / 'task.toml').write_text('''version = "1.0"
artifacts = ["/app/"]
[agent]
timeout_sec = 300
[environment]
cpus = 1
memory_mb = 4096
network_mode = "no-network"
[verifier]
environment_mode = "separate"
timeout_sec = 60
[verifier.environment]
network_mode = "no-network"
'''.replace('artifacts = ["/app/"]', 'artifacts = [' + json.dumps(artifact) + ']'))
    settings = {'agent': {'system_template': 'Use bash.', 'instance_template': '{{ task }}', 'cost_limit': 0},
        'model': {'model_class': 'minisweagent.models.test_models.DeterministicModel', 'outputs': [
            make_output('write', [{'command': f'mkdir -p {Path(result_file).parent}; printf answer > {result_file}'}]),
            make_output('submit', [{'command': 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'}])]},
        'environment': {'image': image, 'cwd': '/app', 'run_args': ['--rm', '--cpus=1', '--memory=4g', '--network=none']}}
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(settings))
    store = tmp_path / 'store'
    evaluated = run(task=task, store=store, output=tmp_path / 'executed', config=config)
    assert evaluated['status'] == 'completed'
    assert evaluated['score']['rewards'] == {'reward': 1.0}
    assert evaluated['new_model_calls'] == 2
    assert evaluated['task_definition_unchanged']
    repo = Repository(store)
    node = repo.get_checkpoint(evaluated['checkpoint_id'])
    assert node['resume_phase'] == 'terminal'
    assert (tmp_path / 'executed/agent/trajectory.json').exists()
    origin = next(value['id'] for value in repo.ancestors(node['id']) if value['model_call_count'] == 1)
    continued = run(task=task, store=store, output=tmp_path / 'continued', checkpoint=origin)
    assert continued['status'] == 'completed' and continued['score']['rewards'] == {'reward': 1.0}
    assert continued['new_model_calls'] == 1
    assert continued['checkpoint_id'] != node['id']
    repeated = run(task=task, store=store, output=tmp_path / 'regraded', checkpoint=node['id'], verify_only=True)
    assert repeated['score']['rewards'] == {'reward': 1.0}
    assert repeated['new_model_calls'] == 0
    assert repeated['evaluation_id'] != evaluated['evaluation_id']
    assert repo.get_branch(node['branch_id'])['head_checkpoint_id'] == node['id']
    # A verifier failure is an evaluation result, never a checkpoint rollback.
    (task / 'tests/test.sh').write_text('mkdir -p /logs/verifier; echo 0 > /logs/verifier/reward.txt\n')
    failed_score = run(task=task, store=store, output=tmp_path / 'failed-score', checkpoint=node['id'], verify_only=True)
    assert failed_score['status'] == 'completed' and failed_score['score']['rewards'] == {'reward': 0.0}
    assert failed_score['verifier_digest'] != repeated['verifier_digest']
    assert repo.get_branch(node['branch_id'])['head_checkpoint_id'] == node['id']
    with repo.catalog.connect() as db:
        assert db.execute('SELECT count(*) FROM evaluations WHERE checkpoint_id=?', (node['id'],)).fetchone()[0] == 3
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
    assert json.loads((tmp_path / 'regraded/result.json').read_text())['exception_info'] is None


def test_artifact_paths_reject_traversal_and_overlapping_exports():
    from minisweagent.mini_checkpoint.harbor_artifacts import artifact_paths
    assert artifact_paths(['/results', '/workspace/output/a.csv']) == ['/results', '/workspace/output/a.csv']
    for invalid in (['/'], ['/tests/test.sh'], ['/app/../etc/passwd'], ['/app/', '/app/submission/a.json']):
        with pytest.raises(ValueError):
            artifact_paths(invalid)
