"""Reconciliation, conservative retention and consistent local backups/exports."""
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import time
from pathlib import Path

from minisweagent.mini_checkpoint.storage import CHUNK, atomic_json, locked, read_json
from minisweagent.mini_checkpoint.tree_storage import file_hash, fsync_dir, new_id


class Maintenance:
    def pin(self, target_kind: str, target_id: str, reason: str) -> str:
        tables = {'checkpoint': 'checkpoints', 'artifact': 'artifacts', 'branch': 'branches', 'run': 'runs', 'batch': 'batches', 'evaluation': 'evaluations', 'operation': 'operations', 'base': 'bases', 'revision': 'revisions'}
        if target_kind not in tables or not reason:
            raise ValueError('Invalid pin')
        self._one(tables[target_kind], target_id)
        key = new_id()
        with self.catalog.transaction() as db:
            db.execute('INSERT INTO pins VALUES(?,?,?,?,?)', (key, target_kind, target_id, reason, time.time()))
        return key

    def unpin(self, pin_id: str) -> None:
        with self.catalog.transaction() as db:
            db.execute('DELETE FROM pins WHERE id=?', (pin_id,))

    def retire_branch(self, branch_id: str) -> None:
        with self.catalog.transaction() as db:
            branch = self._one('branches', branch_id, db)
            if branch['active_run_id']:
                raise ValueError('Cannot retire an active branch')
            db.execute("UPDATE branches SET status='retired' WHERE id=?", (branch_id,))

    def _roots(self) -> set[str]:
        with self.catalog.connect() as db:
            roots = {r[0] for r in db.execute("SELECT head_checkpoint_id FROM branches WHERE status='retained' AND head_checkpoint_id IS NOT NULL UNION SELECT checkpoint_id FROM batch_sources UNION SELECT COALESCE(last_checkpoint_id,source_checkpoint_id) FROM runs WHERE status IN ('running','restoring') UNION SELECT COALESCE(checkpoint_id,expected_head) FROM operations WHERE status IN ('staging','published','active') UNION SELECT COALESCE(e.checkpoint_id,r.last_checkpoint_id) FROM evaluations e JOIN runs r ON r.id=e.run_id UNION SELECT source_checkpoint_id FROM comparison_pairs") if r[0]}
            for pin in db.execute('SELECT * FROM pins'):
                kind, key = pin['target_kind'], pin['target_id']
                if kind == 'checkpoint':
                    roots.add(key)
                elif kind == 'branch':
                    branch = self._one('branches', key, db)
                    roots.update(v for v in (branch['head_checkpoint_id'], branch['fork_checkpoint_id']) if v)
                elif kind == 'run':
                    run = self._one('runs', key, db)
                    roots.update(v for v in (run['last_checkpoint_id'], run['source_checkpoint_id']) if v)
                elif kind == 'batch':
                    roots.update(r[0] for r in db.execute('SELECT head_checkpoint_id FROM branches WHERE batch_id=? AND head_checkpoint_id IS NOT NULL', (key,)))
            for pair in db.execute('SELECT * FROM comparison_pairs'):
                for key in (pair['control_run_id'], pair['candidate_run_id']):
                    row = self._one('runs', key, db)
                    roots.update(v for v in (row['last_checkpoint_id'], row['source_checkpoint_id']) if v)
        return roots

    def reachable(self) -> set[str]:
        result = set()
        for key in self._roots():
            result.update(row['id'] for row in self._chain(key))
        return result

    def archive_unretained(self, checkpoint_id: str) -> dict:
        """Explicit destructive payload release; metadata and sealed audits remain."""
        with locked(self.root / 'maintenance'):
            if checkpoint_id in self.reachable():
                raise ValueError('Checkpoint is retained by a head, pin, experiment or active operation')
            with self.catalog.transaction() as db:
                rows = db.execute('WITH RECURSIVE sub(id) AS (SELECT ? UNION SELECT c.id FROM checkpoints c JOIN sub ON c.parent_id=sub.id) SELECT id FROM sub', (checkpoint_id,)).fetchall()
                ids = [r[0] for r in rows]
                if set(ids) & self.reachable():
                    raise ValueError('A descendant is retained')
                artifacts = {r[0] for key in ids for r in db.execute("SELECT artifact_id FROM checkpoint_artifacts WHERE checkpoint_id=? AND role!='audit'", (key,))}
                pinned = {r[0] for r in db.execute("SELECT target_id FROM pins WHERE target_kind='artifact'")}
                if artifacts & pinned:
                    raise ValueError('Payload artifact is pinned')
                db.executemany("UPDATE checkpoints SET availability='unavailable' WHERE id=?", [(key,) for key in ids])
            removed = []
            for key in ids:
                path = self.root / 'checkpoints' / key / 'agent.json'
                path.unlink(missing_ok=True)
            for key in artifacts:
                with self.catalog.connect() as db:
                    retained = db.execute("SELECT 1 FROM checkpoint_artifacts ca JOIN checkpoints c ON c.id=ca.checkpoint_id WHERE ca.artifact_id=? AND c.availability IN ('local','remote_verified') LIMIT 1", (key,)).fetchone()
                if not retained:
                    row = self._one('artifacts', key)
                    self.payloads.path(row['path']).unlink(missing_ok=True)
                    with self.catalog.transaction() as db:
                        db.execute("UPDATE artifacts SET availability='unavailable' WHERE id=?", (key,))
                    removed.append(key)
            return {'archived_checkpoints': ids, 'released_artifacts': removed, 'audit_retained': True}

    def gc(self, grace_seconds: float = 86400, *, dry_run: bool = True) -> dict:
        if grace_seconds < 0:
            raise ValueError('Negative grace period')
        cutoff, candidates = time.time() - grace_seconds, []
        with locked(self.root / 'maintenance'):
            with self.catalog.connect() as db:
                registered = {r[0] for r in db.execute('SELECT id FROM artifacts')}
                pinned = {r[0] for r in db.execute("SELECT target_id FROM pins WHERE target_kind IN ('artifact','operation')")}
                active = {r[0] for r in db.execute("SELECT id FROM operations WHERE status IN ('staging','published','active')")}
            if active:
                return {'dry_run': dry_run, 'orphan_paths': [], 'blocked_active_operations': sorted(active), 'registered_history_deleted': False}
            # Registered history is never automatically collected, reachable or otherwise.
            for folder in (self.root / 'artifacts').glob('*'):
                if folder.name not in registered | pinned and folder.stat().st_mtime < cutoff:
                    candidates.append(str(folder.relative_to(self.root)))
            with self.catalog.connect() as db:
                registered_checkpoints = {r[0] for r in db.execute('SELECT id FROM checkpoints')}
            for folder in (self.root / 'checkpoints').glob('*'):
                if folder.name not in registered_checkpoints and folder.stat().st_mtime < cutoff:
                    candidates.append(str(folder.relative_to(self.root)))
            for folder in (self.root / 'staging').glob('*'):
                if folder.name not in active | pinned and folder.stat().st_mtime < cutoff:
                    candidates.append(str(folder.relative_to(self.root)))
            if not dry_run:
                for relative in candidates:
                    folder = self.payloads.path(relative)
                    if folder.is_dir():
                        shutil.rmtree(folder)
            return {'dry_run': dry_run, 'orphan_paths': candidates, 'registered_history_deleted': False}

    def reconcile(self, *, cleanup: bool = False, verify_payloads: bool = True) -> dict:
        now, lost, aborted, damaged, resources = time.time(), [], [], [], []
        with self.catalog.transaction() as db:
            for row in db.execute("SELECT * FROM runs WHERE status IN ('running','restoring') AND heartbeat_at<?", (now - self.lease_seconds,)).fetchall():
                db.execute("UPDATE runs SET status='lost' WHERE id=?", (row['id'],))
                db.execute('UPDATE branches SET active_run_id=NULL,fencing_token=fencing_token+1 WHERE active_run_id=?', (row['id'],))
                lost.append(row['id'])
            for op in db.execute("SELECT o.* FROM operations o LEFT JOIN runs r ON r.id=o.run_id WHERE o.status IN ('staging','published','active') AND (r.id IS NULL OR r.status NOT IN ('running','restoring'))").fetchall():
                db.execute("UPDATE operations SET status='aborted',error_kind='interrupted',updated_at=? WHERE id=?", (now, op['id']))
                aborted.append(op['id'])
        with self.catalog.connect() as db:
            checkpoints = [r[0] for r in db.execute("SELECT id FROM checkpoints WHERE availability='local'")]
            runs = [dict(r) for r in db.execute('SELECT * FROM runs')]
        from minisweagent.mini_checkpoint.repository import Unavailable
        for key in checkpoints if verify_payloads else []:
            try:
                self.resolve_restore_plan(key, verify=True)
            except (Unavailable, FileNotFoundError, ValueError) as error:
                damaged.append({'checkpoint_id': key, 'error': str(error)})
        for run in runs:
            path = self.root / 'runs' / run['id'] / 'events.jsonl'
            with self.catalog.connect() as db:
                row = db.execute('SELECT MAX(offset+length) FROM event_offsets WHERE run_id=?', (run['id'],)).fetchone()
            extra = max(0, path.stat().st_size - (row[0] or 0)) if path.exists() else 0
            if extra:
                metrics = json.loads(run['metrics_json']) | {'unindexed_tail_bytes': extra}
                with self.catalog.transaction() as db:
                    db.execute('UPDATE runs SET metrics_json=? WHERE id=?', (json.dumps(metrics), run['id']))
        if cleanup:
            with self.catalog.connect() as db:
                owned = [dict(r) for r in db.execute("SELECT res.* FROM resources res JOIN runs r ON r.id=res.run_id WHERE res.status='owned' AND r.status IN ('lost','cancelled','failed')")]
            for resource in owned:
                identity = json.loads(resource['identity_json'])
                if identity.get('host') != socket.gethostname():
                    continue
                try:
                    os.kill(identity['host_pid'], 0)
                except ProcessLookupError:
                    pass
                else:
                    continue
                result = subprocess.run(['docker', 'inspect', identity['container_id']], capture_output=True, text=True)
                if result.returncode == 0:
                    actual = json.loads(result.stdout)[0]
                    if any(actual[key] != identity[key] for key in ('Id','Image','Created','Name')):
                        raise ValueError('Resource ownership check failed')
                    subprocess.run(['docker', 'rm', '-f', identity['container_id']], check=True, capture_output=True)
                self.release_resource(resource['id'])
                resources.append(resource['id'])
        return {'lost_runs': lost, 'aborted_operations': aborted, 'damaged': damaged, 'cleaned_resources': resources, 'orphans_preserved': True}

    @staticmethod
    def _copy_file(source: Path, target: Path, length: int | None = None) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as src, target.open('xb') as dst:
            remaining = length
            while remaining is None or remaining > 0:
                data = src.read(CHUNK if remaining is None else min(CHUNK, remaining))
                if not data:
                    if remaining:
                        raise ValueError('Truncated backup source')
                    break
                dst.write(data)
                if remaining is not None:
                    remaining -= len(data)
            dst.flush()
            os.fsync(dst.fileno())
        fsync_dir(target.parent)

    def backup(self, output: Path, *, checkpoint_id: str | None = None) -> dict:
        """SQLite online backup + immutable dependencies; no copying an active WAL database file."""
        output = Path(output).absolute()
        if output.exists():
            raise FileExistsError(output)
        plan = self.resolve_restore_plan(checkpoint_id, verify=True) if checkpoint_id else None
        temporary = output.with_name('.pending-' + new_id())
        temporary.mkdir(parents=True, mode=0o700)
        with locked(self.root / 'maintenance'):
            target_db = sqlite3.connect(temporary / 'catalog.sqlite')
            try:
                with self.catalog.connect() as source:
                    source.backup(target_db)
            finally:
                target_db.close()
            target_db = sqlite3.connect(temporary / 'catalog.sqlite')
            target_db.row_factory = sqlite3.Row
            try:
                selected = set(plan['checkpoint_ids']) if plan else {r[0] for r in target_db.execute('SELECT id FROM checkpoints')}
                artifact_ids = {r[0] for key in selected for r in target_db.execute('SELECT artifact_id FROM checkpoint_artifacts WHERE checkpoint_id=?', (key,))}
                if not plan:
                    artifact_ids.update(r[0] for r in target_db.execute('SELECT evidence_artifact_id FROM evaluations WHERE evidence_artifact_id IS NOT NULL'))
                for table, path_key in (('revisions','manifest_path'),('bases','manifest_path'),('batches','spec_path'),('interventions','provenance_path')):
                    for row in target_db.execute(f'SELECT * FROM {table}'):
                        path = self.payloads.path(row[path_key])
                        if path.exists():
                            self._copy_file(path, temporary / row[path_key])
                            if table == 'revisions' and path.with_name('source.tar').exists():
                                self._copy_file(path.with_name('source.tar'), (temporary / row[path_key]).with_name('source.tar'))
                for key in selected:
                    row = target_db.execute('SELECT * FROM checkpoints WHERE id=?', (key,)).fetchone()
                    for name in ('manifest.json', 'agent.json'):
                        source = self.root / 'checkpoints' / key / name
                        if source.exists():
                            self._copy_file(source, temporary / 'checkpoints' / key / name)
                for key in artifact_ids:
                    row = target_db.execute('SELECT * FROM artifacts WHERE id=?', (key,)).fetchone()
                    if row['availability'] == 'local':
                        self._copy_file(self.payloads.path(row['path']), temporary / row['path'])
                        self._copy_file(self.root / 'artifacts' / key / 'descriptor.json', temporary / 'artifacts' / key / 'descriptor.json')
                        if file_hash(temporary / row['path'], self.quota) != (row['size'], row['sha256']):
                            raise ValueError('Backup checksum mismatch')
                if plan:
                    for row in target_db.execute('SELECT id FROM checkpoints').fetchall():
                        if row['id'] not in selected:
                            target_db.execute("UPDATE checkpoints SET availability='unavailable' WHERE id=?", (row['id'],))
                    for row in target_db.execute('SELECT id FROM artifacts').fetchall():
                        if row['id'] not in artifact_ids:
                            target_db.execute("UPDATE artifacts SET availability='unavailable' WHERE id=?", (row['id'],))
                    target_db.execute('DELETE FROM evaluations WHERE checkpoint_id IS NULL OR checkpoint_id NOT IN (SELECT id FROM checkpoints WHERE availability=\'local\')')
                # Export run journals only through included checkpoints; a backup keeps all indexed bytes.
                for run in target_db.execute('SELECT * FROM runs').fetchall():
                    if plan:
                        audit_ids = [r[0] for key in selected for r in target_db.execute("SELECT ca.artifact_id FROM checkpoint_artifacts ca JOIN artifacts a ON a.id=ca.artifact_id WHERE ca.checkpoint_id=? AND a.kind='audit'", (key,))]
                        max_seq = -1
                        for audit_id in audit_ids:
                            path = temporary / 'artifacts' / audit_id / 'payload'
                            with path.open('rb') as stream:
                                for line in stream:
                                    value = json.loads(line)
                                    if value['source_run_id'] == run['id']:
                                        max_seq = max(max_seq, value['local_seq'])
                        target_db.execute('DELETE FROM event_offsets WHERE run_id=? AND local_seq>?', (run['id'], max_seq))
                        target_db.execute('UPDATE runs SET event_count=?,committed_events=?,metrics_json=\'{}\' WHERE id=?', (max_seq + 1, max_seq + 1, run['id']))
                    end = target_db.execute('SELECT MAX(offset+length) FROM event_offsets WHERE run_id=?', (run['id'],)).fetchone()[0] or 0
                    directory = temporary / 'runs' / run['id']
                    directory.mkdir(parents=True, exist_ok=True)
                    source = self.root / 'runs' / run['id'] / 'events.jsonl'
                    if end:
                        self._copy_file(source, directory / 'events.jsonl', end)
                    else:
                        (directory / 'events.jsonl').touch()
                    origin = {k: run[k] for k in run.keys() if k != 'owner_token'}
                    atomic_json(directory / 'run.json', origin)
                target_db.execute("UPDATE runs SET status='lost' WHERE status IN ('running','restoring')")
                target_db.execute('UPDATE branches SET active_run_id=NULL,fencing_token=fencing_token+1')
                target_db.execute("UPDATE resources SET status='detached'")
                target_db.execute("UPDATE operations SET status='aborted',error_kind='backup-clone' WHERE status!='committed'")
                if checkpoint_id:
                    target_db.execute('INSERT INTO pins VALUES(?,?,?,?,?)', (new_id(), 'checkpoint', checkpoint_id, 'export root', time.time()))
                target_db.commit()
                if target_db.execute('PRAGMA foreign_key_check').fetchall():
                    raise ValueError('Backup catalog foreign key error')
            finally:
                target_db.close()
            atomic_json(temporary / 'backup.json', {'kind': 'mini-tree-backup-v1', 'checkpoint_id': checkpoint_id, 'created_at': time.time(), 'remote_verified': False})
            fsync_dir(temporary)
            os.rename(temporary, output)
            fsync_dir(output.parent)
        return {'output': str(output), 'checkpoint_id': checkpoint_id, 'source_deleted': False}
