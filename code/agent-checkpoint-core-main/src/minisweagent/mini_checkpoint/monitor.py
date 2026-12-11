"""Bounded read model for the training monitor."""
import json
import time
from pathlib import Path

from minisweagent.mini_checkpoint.agent_adapter import sanitized
from minisweagent.mini_checkpoint.repository import Repository

PAGE = Path(__file__).with_name('web') / 'monitor.html'
MAX_EVOLUTION_BYTES = 512 * 1024


def evolution_snapshot(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    with path.open('rb') as stream:
        raw = stream.read(MAX_EVOLUTION_BYTES + 1)
    if len(raw) > MAX_EVOLUTION_BYTES:
        raise ValueError('Evolution snapshot exceeds 512 KiB')
    snapshot = json.loads(raw)
    if not isinstance(snapshot, dict) or snapshot.get('version') != 1:
        raise ValueError('Expected an evolution snapshot with version 1')
    rounds = snapshot.get('rounds')
    if not isinstance(rounds, list) or any(
        not isinstance(row, dict) or not isinstance(row.get('id'), str)
        or type(row.get('number')) is not int or not isinstance(row.get('components'), list)
        or any(not isinstance(item, dict) or not isinstance(item.get('id'), str) for item in row['components'])
        for row in rounds
    ):
        raise ValueError('Expected rounds with an ID, iteration number and component list')
    return sanitized(snapshot)


def overview(repository: Repository, task_id: str | None = None) -> dict:
    with repository.catalog.connect() as db:
        db.execute('BEGIN')
        tasks = [dict(row) for row in db.execute('''
            SELECT t.id, t.instance_key AS name, count(r.id) AS runs,
                   sum(CASE WHEN r.status IN ('running','restoring') THEN 1 ELSE 0 END) AS active
            FROM tasks t LEFT JOIN branches b ON b.task_id=t.id
            LEFT JOIN runs r ON r.branch_id=b.id GROUP BY t.id
            ORDER BY active DESC, max(r.created_at) DESC, t.id LIMIT 200
        ''')]
        selected = task_id or (tasks[0]['id'] if tasks else None)
        counts = dict(db.execute('SELECT status,count(*) FROM runs GROUP BY status'))
        runs = [dict(row) for row in db.execute('''
            SELECT r.id,b.task_id,b.name AS branch,b.id AS branch_id,r.status,
                   r.source_checkpoint_id AS source,r.last_checkpoint_id AS head,
                   r.inherited_calls,r.heartbeat_at,r.created_at,r.batch_id,
                   cp.model_call_count AS calls,r.revision_id,
                   (SELECT e.score_json FROM evaluations e WHERE e.run_id=r.id
                    AND e.status='completed' ORDER BY e.created_at DESC,e.id DESC LIMIT 1) AS score
            FROM runs r JOIN branches b ON b.id=r.branch_id
            LEFT JOIN checkpoints cp ON cp.id=r.last_checkpoint_id
            WHERE b.task_id=?
            ORDER BY (r.status IN ('running','restoring')) DESC,r.created_at DESC,r.id DESC LIMIT 201
        ''', (selected,))]
        checkpoints = [dict(row) for row in db.execute('''
            SELECT id,parent_id,run_id,branch_id,model_call_count AS calls,resume_phase,availability
            FROM checkpoints WHERE task_id=? ORDER BY created_at,id LIMIT 1201
        ''', (selected,))]
    for task in tasks:
        if task['name'] == 'Harbor task':
            task['name'] += f" · {task['id'][:8]}"
    for run in runs:
        score = json.loads(run.pop('score') or '{}')
        rewards = score.get('rewards') or {}
        reward = rewards.get('reward', score.get('reward'))
        run['reward'] = reward if type(reward) in (int, float) else None
        run['lease_stale'] = (run['status'] in ('restoring', 'running')
                              and run['heartbeat_at'] < time.time() - repository.lease_seconds)
    return dict(tasks=tasks, task_id=selected, counts=counts, runs=runs[:200], checkpoints=checkpoints[:1200],
                runs_truncated=len(runs)>200, checkpoints_truncated=len(checkpoints)>1200)
