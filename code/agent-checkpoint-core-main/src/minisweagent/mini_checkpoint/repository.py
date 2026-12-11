"""Public local Repository: immutable payloads, transactional tree and RSI identities."""
import base64
import hashlib
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

from minisweagent.mini_checkpoint.catalog import Catalog
from minisweagent.mini_checkpoint.tree_maintenance import Maintenance
from minisweagent.mini_checkpoint.storage import MAX_JSON, atomic_json, canonical, digest, identifier, locked, read_json
from minisweagent.mini_checkpoint.tree_storage import Payloads, file_hash, fsync_dir, new_id

ACTIVE = ('restoring', 'running')
AVAILABLE = ('local', 'remote_verified')


class Conflict(ValueError):
    pass


class Unavailable(ValueError):
    pass


class Cancelled(Conflict):
    pass


class InjectedCrash(RuntimeError):
    pass


class Repository(Maintenance):
    def __init__(self, root: Path, *, quota: int = 4 * 1024**3, lease_seconds: float = 120):
        self.root = Path(root).absolute()
        if self.root.resolve() != self.root or lease_seconds <= 0:
            raise ValueError('Use a local nonsymlink store and positive lease duration')
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.quota, self.lease_seconds = quota, lease_seconds
        self.catalog = Catalog(self.root)
        self.payloads = Payloads(self.root, quota)

    def _one(self, table: str, key: str, db=None) -> dict:
        if db is None:
            with self.catalog.connect() as connection:
                return self._one(table, key, connection)
        row = db.execute(f'SELECT * FROM {table} WHERE id=?', (identifier(key),)).fetchone()
        if row is None:
            raise KeyError(f'{table}: {key}')
        return dict(row)

    def _safe(self, value: object) -> None:
        from minisweagent.mini_checkpoint.agent_adapter import sanitized, SECRET
        if sanitized(value) != value:
            raise ValueError('Secret fields must be injected, not stored')
        raw = canonical(value)
        if any(v.encode() in raw for k, v in os.environ.items() if SECRET.search(k) and len(v) >= 8):
            raise ValueError('Credential value in metadata')

    def get_branch(self, branch_id: str) -> dict:
        return self._one('branches', branch_id)

    def get_run(self, run_id: str) -> dict:
        value = self._one('runs', run_id)
        value.pop('owner_token', None)
        value['metrics'] = json.loads(value.pop('metrics_json'))
        value['uncommitted_tail'] = value['event_count'] > value['committed_events']
        return value

    def _manifest(self, relative: str, expected: str) -> dict:
        value = read_json(self.payloads.path(relative))
        if digest(value) != expected:
            raise Unavailable('Manifest checksum mismatch')
        return value

    def get_checkpoint(self, checkpoint_id: str) -> dict:
        row = self._one('checkpoints', checkpoint_id)
        base = self._one('bases', row['base_id'])
        row['base_availability'] = base['availability']
        row['can_continue_recorded_dependencies'] = row['availability'] in AVAILABLE and base['availability'] in AVAILABLE and row['resume_phase'] == 'next_query'
        row['boundary'] = {'kind': row['boundary_kind'], 'decision_cursor': row['decision_cursor'], 'model_call_count': row['model_call_count'], 'audit_cursor': row['audit_cursor'], 'resume_phase': row['resume_phase']}
        return row

    def manifest(self, checkpoint_id: str, *, audit_only: bool = False) -> dict:
        row = self._one('checkpoints', checkpoint_id)
        if row['availability'] not in AVAILABLE and not audit_only:
            raise Unavailable('Checkpoint is ' + row['availability'])
        try:
            return self._manifest(row['manifest_path'], row['manifest_digest'])
        except FileNotFoundError:
            self._mark_checkpoint(checkpoint_id, 'unavailable')
            raise Unavailable('Checkpoint manifest missing') from None
        except Unavailable:
            self._mark_checkpoint(checkpoint_id, 'corrupt')
            raise

    def create_task(self, instance_key: str, dataset_revision: str, instruction_digest: str, verifier_digest: str) -> str:
        key = new_id()
        with self.catalog.transaction() as db:
            db.execute('INSERT INTO tasks VALUES(?,?,?,?,?,?)', (key, dataset_revision, instance_key, instruction_digest, verifier_digest, time.time()))
        return key

    def create_revision(self, manifest: dict, *, source: Path | None = None) -> str:
        self._safe(manifest)
        key, sha = new_id(), digest(manifest)
        with self.catalog.connect() as db:
            row = db.execute('SELECT id FROM revisions WHERE manifest_digest=?', (sha,)).fetchone()
        if row:
            return row['id']
        path = self.root / 'revisions' / key / 'manifest.json'
        atomic_json(path, manifest)
        if source:
            file_hash(source, self.quota)
            shutil.copyfile(source, path.with_name('source.tar'))
        with self.catalog.transaction() as db:
            existing = db.execute('SELECT id FROM revisions WHERE manifest_digest=?', (sha,)).fetchone()
            if existing:
                return existing['id']
            db.execute('INSERT INTO revisions VALUES(?,?,?,?,?,?,?)', (key, manifest.get('upstream_sha'), manifest.get('adapter_sha256', sha), digest(manifest.get('dependencies', {})), digest(manifest.get('templates', {})), sha, str(path.relative_to(self.root))))
        return key

    def create_base(self, contract: dict, filesystem: dict) -> str:
        key, contract_sha = new_id(), digest(contract)
        with self.catalog.connect() as db:
            old = db.execute('SELECT id FROM bases WHERE contract_digest=?', (contract_sha,)).fetchone()
        if old:
            return old['id']
        value = {'schema': 'mini-tree-base-v1', 'contract': contract, 'filesystem': filesystem}
        path = self.root / 'bases' / key / 'manifest.json'
        atomic_json(path, value)
        with self.catalog.transaction() as db:
            old = db.execute('SELECT id FROM bases WHERE contract_digest=?', (contract_sha,)).fetchone()
            if old:
                return old['id']
            db.execute('INSERT INTO bases VALUES(?,?,?,?,?,?)', (key, digest(value), contract_sha, contract['platform'], 'local', str(path.relative_to(self.root))))
        return key

    def base(self, base_id: str) -> dict:
        row = self._one('bases', base_id)
        if row['availability'] not in AVAILABLE:
            raise Unavailable('Base environment unavailable')
        try:
            return self._manifest(row['manifest_path'], row['manifest_digest'])
        except (FileNotFoundError, Unavailable):
            with self.catalog.transaction() as db:
                db.execute("UPDATE bases SET availability='unavailable' WHERE id=?", (base_id,))
                db.execute("UPDATE checkpoints SET availability='unavailable' WHERE base_id=?", (base_id,))
            raise Unavailable('Base manifest missing or corrupt') from None

    def check_base_image(self, base_id: str) -> dict:
        import subprocess
        row = self._one('bases', base_id)
        value = self._manifest(row['manifest_path'], row['manifest_digest'])
        image = value['contract']['image_id']
        if not image.startswith('sha256:') or len(image) != 71:
            raise ValueError('Base does not declare an immutable Docker image ID')
        result = subprocess.run(['docker', 'image', 'inspect', image], capture_output=True, text=True, timeout=30)
        available = result.returncode == 0 and json.loads(result.stdout)[0]['Id'] == image
        with self.catalog.transaction() as db:
            db.execute('UPDATE bases SET availability=? WHERE id=?', ('local' if available else 'unavailable', base_id))
        return {'base_id': base_id, 'image_id': image, 'available': available}

    def create_batch(self, name: str, spec: dict, *, draft: bool = True) -> str:
        key = new_id()
        self._validate_spec(spec)
        path = self.root / 'batches' / key / 'spec.json'
        atomic_json(path, spec)
        with self.catalog.transaction() as db:
            db.execute('INSERT INTO batches VALUES(?,?,?,?,?,?)', (key, name, digest(spec), str(path.relative_to(self.root)), time.time(), 'draft' if draft else 'frozen'))
            for task in spec['task_ids']:
                self._one('tasks', task, db)
                db.execute('INSERT INTO batch_tasks VALUES(?,?)', (key, task))
            for checkpoint in spec['source_checkpoint_ids']:
                db.execute('INSERT INTO batch_sources VALUES(?,?)', (key, checkpoint))
        return key

    def _validate_spec(self, spec: dict) -> None:
        self._safe(spec)
        required = {'task_ids', 'source_checkpoint_ids', 'baseline_revision_id', 'candidate_revision_id', 'intervention_ids', 'model', 'budget_policy', 'repetitions', 'random_settings', 'verifier_digest', 'metrics'}
        if not required <= spec.keys() or type(spec['repetitions']) is not int or spec['repetitions'] < 1:
            raise ValueError('Incomplete batch design')
        for key in ('baseline_revision_id', 'candidate_revision_id'):
            self._one('revisions', spec[key])
        for checkpoint in spec['source_checkpoint_ids']:
            self.get_checkpoint(checkpoint)
        for intervention in spec['intervention_ids']:
            self._one('interventions', intervention)
        if not spec['task_ids'] or not spec['metrics']:
            raise ValueError('Batch needs tasks and predefined metrics')

    def update_batch(self, batch_id: str, spec: dict) -> None:
        self._validate_spec(spec)
        old = self._one('batches', batch_id)
        if old['design_status'] != 'draft':
            raise Conflict('Executed batch design is frozen')
        path = self.root / 'batches' / batch_id / (digest(spec) + '.json')
        atomic_json(path, spec)
        with self.catalog.transaction() as db:
            changed = db.execute("UPDATE batches SET spec_digest=?,spec_path=? WHERE id=? AND design_status='draft' AND spec_digest=?", (digest(spec), str(path.relative_to(self.root)), batch_id, old['spec_digest'])).rowcount
            if changed != 1:
                raise Conflict('Batch changed or frozen during update')
            db.execute('DELETE FROM batch_tasks WHERE batch_id=?', (batch_id,))
            db.execute('DELETE FROM batch_sources WHERE batch_id=?', (batch_id,))
            db.executemany('INSERT INTO batch_tasks VALUES(?,?)', [(batch_id, task) for task in spec['task_ids']])
            db.executemany('INSERT INTO batch_sources VALUES(?,?)', [(batch_id, key) for key in spec['source_checkpoint_ids']])

    def create_intervention(self, source_revision: str, target_revision: str, changes: dict, reason: str) -> str:
        self._safe(changes)
        if not changes or not reason:
            raise ValueError('Intervention needs exact changes and provenance')
        for path, value in changes.items():
            safe = path.startswith('revision.') or path.startswith('config.agent.') or path in {
                'config.environment.timeout', 'config.model.type', 'config.model.source_sha256',
                'config.model.config.model_name', 'config.model.config.observation_template',
            } or path.startswith(('config.model.config.model_kwargs.', 'config.environment.timeout_recovery.')) or path == 'config.environment.timeout_recovery'
            if not safe or any(word in path.lower() for word in ('api_base', 'api_key', 'authorization', 'permission', 'run_args', 'forward_env', 'executable', 'capability')) or set(value) != {'before', 'after'}:
                raise ValueError('Intervention cannot relax a safety boundary or change the model destination')
        key = new_id()
        value = {'source_revision_id': source_revision, 'target_revision_id': target_revision, 'changes': changes, 'reason': reason}
        path = self.root / 'interventions' / key / 'manifest.json'
        atomic_json(path, value)
        with self.catalog.transaction() as db:
            db.execute('INSERT INTO interventions VALUES(?,?,?,?,?)', (key, source_revision, target_revision, digest(changes), str(path.relative_to(self.root))))
        return key

    def fork(self, checkpoint_id: str | None, name: str, batch_id: str, task_id: str, *, base_id: str | None = None) -> str:
        if checkpoint_id:
            self.resolve_restore_plan(checkpoint_id, verify=True)
        key = new_id()
        with self.catalog.transaction() as db:
            batch = self._one('batches', batch_id, db)
            spec = self._manifest(batch['spec_path'], batch['spec_digest'])
            if checkpoint_id and spec['source_checkpoint_ids'] and checkpoint_id not in spec['source_checkpoint_ids']:
                raise ValueError('Fork source is outside the batch design')
            if task_id not in spec['task_ids']:
                raise ValueError('Task is not part of the batch design')
            if checkpoint_id:
                parent = self._one('checkpoints', checkpoint_id, db)
                if parent['availability'] not in AVAILABLE or parent['task_id'] != task_id or parent['resume_phase'] != 'next_query':
                    raise ValueError('Fork task mismatch or terminal node')
                if base_id and base_id != parent['base_id']:
                    raise ValueError('Fork base mismatch')
                base_id = parent['base_id']
            db.execute('INSERT INTO branches(id,name,batch_id,task_id,base_id,fork_checkpoint_id,head_checkpoint_id,created_at) VALUES(?,?,?,?,?,?,?,?)', (key, name, batch_id, task_id, base_id, checkpoint_id, checkpoint_id, time.time()))
        return key

    def start_run(self, branch_id: str, revision_id: str, config_digest: str, *, intervention_id: str | None = None, tail_policy: str = 'reject', _importing: bool = False) -> dict:
        if tail_policy not in ('reject', 'discard-in-isolated-clone'):
            raise ValueError('Unknown uncommitted-tail policy')
        key, token, now = new_id(), new_id(), time.time()
        branch = self.get_branch(branch_id)
        source = branch['head_checkpoint_id']
        state = self.load_agent(source) if source else None
        with self.catalog.transaction() as db:
            branch = self._one('branches', branch_id, db)
            if branch['status'] != 'retained' and not (_importing and branch['status'] == 'imported'):
                raise Conflict('Branch is retired or unavailable')
            if branch['head_checkpoint_id'] != source:
                raise Conflict('Head changed during run setup')
            if source:
                cp = self._one('checkpoints', source, db)
                if cp['resume_phase'] != 'next_query':
                    raise ValueError('Terminal checkpoint is inspect-only')
                tails = db.execute("SELECT id FROM runs WHERE last_checkpoint_id=? AND (event_count>committed_events OR status IN ('lost','failed','cancelled') OR (status IN ('running','restoring') AND heartbeat_at<?) OR json_extract(metrics_json,'$.unindexed_tail_bytes')>0)", (source, now - self.lease_seconds)).fetchall()
                if tails and tail_policy == 'reject':
                    raise Conflict('Uncommitted tail exists; explicitly acknowledge discard-in-isolated-clone')
            if branch['active_run_id']:
                old = self._one('runs', branch['active_run_id'], db)
                if old['status'] in ACTIVE and old['heartbeat_at'] >= now - self.lease_seconds:
                    raise Conflict('Branch already has an active writer')
                db.execute("UPDATE runs SET status='lost' WHERE id=? AND status IN ('running','restoring')", (old['id'],))
            if source is None and tail_policy == 'reject':
                uncertain = db.execute("SELECT 1 FROM runs WHERE branch_id=? AND (status IN ('lost','failed','cancelled') OR (status IN ('running','restoring') AND heartbeat_at<?)) LIMIT 1", (branch_id, now - self.lease_seconds)).fetchone()
                if uncertain:
                    raise Conflict('Uncommitted root attempt requires explicit tail policy')
            self._one('revisions', revision_id, db)
            if source and (revision_id != cp['revision_id'] or config_digest != digest(state['config'])) and not intervention_id:
                raise Conflict('Revision change requires an intervention')
            if intervention_id:
                intervention = self._one('interventions', intervention_id, db)
                if not source or (intervention['source_revision_id'], intervention['target_revision_id']) != (cp['revision_id'], revision_id):
                    raise ValueError('Intervention revision mismatch')
            batch = self._one('batches', branch['batch_id'], db)
            design = self._manifest(batch['spec_path'], batch['spec_digest'])
            if revision_id not in (design['baseline_revision_id'], design['candidate_revision_id']) or (intervention_id and intervention_id not in design['intervention_ids']):
                raise ValueError('Run revision/intervention is outside the frozen batch design')
            db.execute("UPDATE batches SET design_status='frozen' WHERE id=?", (branch['batch_id'],))
            attempt = db.execute('SELECT COUNT(*) FROM runs WHERE branch_id=?', (branch_id,)).fetchone()[0] + 1
            fence = branch['fencing_token'] + 1
            cost = 0.0 if state is None or state['n_calls'] == 0 else state['cost'] if self.cost_known(state) else None
            db.execute('INSERT INTO runs(id,branch_id,batch_id,source_checkpoint_id,revision_id,effective_config_digest,intervention_id,attempt_index,status,owner_token,fencing_token,heartbeat_at,created_at,last_checkpoint_id,inherited_calls,inherited_cost,inherited_seconds,tail_policy) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (key, branch_id, branch['batch_id'], source, revision_id, config_digest, intervention_id, attempt, 'restoring', token, fence, now, now, source, state['n_calls'] if state else 0, cost, state['elapsed_seconds'] if state else 0, tail_policy))
            db.execute('UPDATE branches SET active_run_id=?,fencing_token=? WHERE id=?', (key, fence, branch_id))
        value = self.get_run(key)
        value['owner_token'] = token
        folder = self.root / 'runs' / key
        folder.mkdir(parents=True, exist_ok=True)
        # Owner tokens are local coordination credentials, not part of portable manifests.
        atomic_json(folder / 'run.json', {k: v for k, v in value.items() if k != 'owner_token'})
        (folder / 'active-pack').mkdir()
        return value

    def get_operation(self, operation_id: str) -> dict:
        return self._one('operations', operation_id)

    def _owner(self, db, run_id: str, owner: str, fence: int, *, check_ttl: bool = True) -> dict:
        run = self._one('runs', run_id, db)
        branch = self._one('branches', run['branch_id'], db)
        if run['status'] == 'cancelled':
            raise Cancelled('Run cancelled')
        if run['owner_token'] != owner or run['fencing_token'] != fence or branch['active_run_id'] != run_id or branch['fencing_token'] != fence or run['status'] not in ACTIVE or (check_ttl and run['heartbeat_at'] < time.time() - self.lease_seconds):
            raise Conflict('Stale or invalid run owner/fencing token')
        return run

    def heartbeat(self, run_id: str, owner: str, fence: int, *, running: bool = True) -> None:
        with self.catalog.transaction() as db:
            self._owner(db, run_id, owner, fence)
            db.execute('UPDATE runs SET heartbeat_at=?,status=? WHERE id=?', (time.time(), 'running' if running else 'restoring', run_id))

    def cancel_run(self, run_id: str) -> None:
        with self.catalog.transaction() as db:
            run = self._one('runs', run_id, db)
            if run['status'] not in ACTIVE:
                return
            db.execute("UPDATE runs SET status='cancelled' WHERE id=?", (run_id,))
            db.execute('UPDATE branches SET active_run_id=NULL,fencing_token=fencing_token+1 WHERE id=? AND active_run_id=?', (run['branch_id'], run_id))

    def finish_run(self, run_id: str, owner: str, fence: int, status: str, metrics: dict | None = None) -> None:
        if metrics:
            self._safe(metrics)
            if len(canonical(metrics)) > 65536:
                raise ValueError('Run metrics quota exceeded')
        if status not in ('completed', 'failed', 'cancelled', 'lost'):
            raise ValueError('Invalid final run status')
        with self.catalog.transaction() as db:
            run = self._one('runs', run_id, db)
            if run['owner_token'] != owner or run['fencing_token'] != fence:
                raise Conflict('Run ownership mismatch')
            if run['status'] in ACTIVE:
                db.execute('UPDATE runs SET status=?,metrics_json=? WHERE id=?', (status, json.dumps(json.loads(run['metrics_json']) | (metrics or {})), run_id))
            db.execute('UPDATE branches SET active_run_id=NULL WHERE id=? AND active_run_id=? AND fencing_token=?', (run['branch_id'], run_id, fence))
            db.execute("UPDATE operations SET status='aborted',error_kind='run-ended-before-commit',updated_at=? WHERE run_id=? AND status IN ('staging','published')", (time.time(), run_id))

    @staticmethod
    def cost_known(state: dict) -> bool:
        model = state['model_state']
        return model['type'].endswith('DeterministicModel') or model['config'].get('cost_tracking') != 'ignore_errors' or all(m.get('extra', {}).get('cost', 0) > 0 for m in state['messages'] if m.get('role') == 'assistant')

    def append_events(self, run_id: str, owner: str, messages: list[dict], *, inherited_cursor: int) -> None:
        directory = self.root / 'runs' / identifier(run_id)
        with locked(directory):
            run = self._one('runs', run_id)
            if run['owner_token'] != owner:
                raise Conflict('Audit owner mismatch')
            with self.catalog.connect() as db:
                last = db.execute('SELECT offset+length AS end FROM event_offsets WHERE run_id=? ORDER BY local_seq DESC LIMIT 1', (run_id,)).fetchone()
            end = last['end'] if last else 0
            path = directory / 'events.jsonl'
            if path.exists() and path.stat().st_size != end:
                raise Conflict('Unindexed audit tail requires reconcile')
            rows = []
            with path.open('ab') as stream:
                for index, message in enumerate(messages, run['event_count']):
                    value = {'schema': 'mini-tree-event-v1', 'id': f'{run_id}:{index}', 'source_run_id': run_id, 'local_seq': index, 'message_index': inherited_cursor + index, 'message': message}
                    raw = canonical(value) + b'\n'
                    if len(raw) > MAX_JSON:
                        raise ValueError('Audit record quota exceeded')
                    offset = stream.tell()
                    stream.write(raw)
                    rows.append((run_id, index, offset, len(raw), hashlib.sha256(raw).hexdigest()))
                stream.flush()
                os.fsync(stream.fileno())
            with self.catalog.transaction() as db:
                current = self._one('runs', run_id, db)
                if current['event_count'] != run['event_count']:
                    raise Conflict('Concurrent audit append')
                db.executemany('INSERT INTO event_offsets VALUES(?,?,?,?,?)', rows)
                db.execute('UPDATE runs SET event_count=event_count+? WHERE id=?', (len(rows), run_id))

    def lifecycle(self, run_id: str, event: dict) -> None:
        directory = self.root / 'runs' / identifier(run_id)
        with locked(directory):
            with (directory / 'lifecycle.jsonl').open('ab') as stream:
                stream.write(canonical({'time': time.time(), **event}) + b'\n')
                stream.flush()
                os.fsync(stream.fileno())

    def artifact(self, artifact_id: str) -> dict:
        row = self._one('artifacts', artifact_id)
        if row['availability'] not in AVAILABLE:
            raise Unavailable('Artifact is ' + row['availability'])
        return row

    def read_artifact_json(self, artifact_id: str) -> dict:
        row = self.artifact(artifact_id)
        return read_json(self.payloads.path(row['path']))

    def begin_operation(self, run_id: str, owner: str, fence: int, request_digest: str, operation_id: str | None = None) -> dict:
        key, now = operation_id or new_id(), time.time()
        identifier(key)
        with self.catalog.transaction() as db:
            old = db.execute('SELECT * FROM operations WHERE id=?', (key,)).fetchone()
            if old:
                if old['run_id'] != run_id or old['request_digest'] != request_digest:
                    raise Conflict('Operation ID reused for a different request')
                return dict(old)
            run = self._owner(db, run_id, owner, fence)
            branch = self._one('branches', run['branch_id'], db)
            db.execute('INSERT INTO operations VALUES(?,?,?,?,?,?,?,?,?,?,?,?)', (key, run_id, 'checkpoint', 'staging', f'staging/{key}', None, request_digest, branch['head_checkpoint_id'], branch['generation'], None, now, now))
        return self._one('operations', key)

    def commit_checkpoint(self, operation_id: str, owner: str, fence: int, manifest: dict, descriptors: list[dict], metrics: dict, *, crash_at: str | None = None) -> str:
        operation = self._one('operations', operation_id)
        if operation['status'] == 'committed':
            return operation['checkpoint_id']
        self._check_published(manifest, descriptors)
        self._verify_layer(manifest, descriptors)
        audit_item = next(v for v in descriptors if v['kind'] == 'audit')
        audit_rows, offset = [], 0
        with self.payloads.path(audit_item['path']).open('rb') as stream:
            for ordinal, line in enumerate(stream):
                event = json.loads(line)
                audit_rows.append((audit_item['id'], ordinal, event['message_index'], offset, len(line), hashlib.sha256(line).hexdigest()))
                offset += len(line)
        if crash_at == 'before_commit':
            raise InjectedCrash(crash_at)
        with self.catalog.transaction() as db:
            operation = self._one('operations', operation_id, db)
            if operation['status'] == 'committed':
                return operation['checkpoint_id']
            if operation['status'] not in ('staging', 'published'):
                raise Conflict('Operation is not publishable')
            run = self._owner(db, operation['run_id'], owner, fence)
            branch = self._one('branches', run['branch_id'], db)
            cp_id, parent = manifest['checkpoint_id'], manifest['parent_checkpoint_id']
            if parent != operation['expected_head'] or branch['head_checkpoint_id'] != parent or branch['generation'] != operation['expected_generation']:
                raise Conflict('Expected head/generation changed')
            if (manifest['run_id'], manifest['branch_id'], manifest['task_instance_id'], manifest['harness_revision_id']) != (run['id'], branch['id'], branch['task_id'], run['revision_id']):
                raise ValueError('Checkpoint/run/task/revision mismatch')
            self._one('bases', manifest['base_environment_id'], db)
            if branch['base_id'] and branch['base_id'] != manifest['base_environment_id']:
                raise ValueError('Branch base mismatch')
            if parent:
                ancestor = self._one('checkpoints', parent, db)
                if ancestor['availability'] not in AVAILABLE or ancestor['task_id'] != branch['task_id'] or ancestor['base_id'] != manifest['base_environment_id']:
                    raise Unavailable('Invalid parent task/base/availability')
            for item in descriptors:
                db.execute('INSERT INTO artifacts VALUES(?,?,?,?,?,?,?)', (item['id'], item['kind'], item['size'], item['sha256'], item['path'], 'local', time.time()))
            db.executemany('INSERT INTO artifact_events VALUES(?,?,?,?,?,?)', audit_rows)
            boundary = manifest['boundary']
            db.execute('INSERT INTO checkpoints VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (cp_id, parent, run['id'], branch['id'], branch['task_id'], manifest['base_environment_id'], run['revision_id'], boundary['decision_cursor'], boundary['model_call_count'], boundary['audit_cursor'], boundary['kind'], boundary['resume_phase'], digest(manifest), f'checkpoints/{cp_id}/manifest.json', time.time(), 'local'))
            if manifest.get('provenance', {}).get('legacy_checkpoint_id'):
                db.execute('INSERT INTO legacy_checkpoints VALUES(?,?)', (manifest['provenance']['legacy_checkpoint_id'], cp_id))
            references = {(item['id'], item['kind']) for item in descriptors}
            references.update((item, 'pack') for item in manifest['archive_segments'])
            for artifact_id, role in references:
                row = db.execute('SELECT availability FROM artifacts WHERE id=?', (artifact_id,)).fetchone()
                if not row or row['availability'] not in AVAILABLE:
                    raise Unavailable('Artifact dependency unavailable')
                db.execute('INSERT INTO checkpoint_artifacts VALUES(?,?,?)', (cp_id, artifact_id, role))
            changed = db.execute('UPDATE branches SET head_checkpoint_id=?,base_id=?,generation=generation+1 WHERE id=? AND generation=? AND head_checkpoint_id IS ? AND active_run_id=? AND fencing_token=?', (cp_id, manifest['base_environment_id'], branch['id'], operation['expected_generation'], parent, run['id'], fence)).rowcount
            if changed != 1:
                raise Conflict('Head compare-and-swap failed')
            db.execute('UPDATE runs SET last_checkpoint_id=?,committed_events=event_count,metrics_json=? WHERE id=?', (cp_id, json.dumps(metrics), run['id']))
            db.execute("UPDATE operations SET status='committed',checkpoint_id=?,updated_at=? WHERE id=?", (cp_id, time.time(), operation_id))
            if crash_at == 'inside_commit':
                raise InjectedCrash(crash_at)
        if crash_at == 'after_commit':
            raise InjectedCrash(crash_at)
        return cp_id

    def _check_published(self, manifest: dict, descriptors: list[dict]) -> None:
        if manifest.get('kind') != 'mini-tree-checkpoint-v1' or manifest.get('schema_version') != 1:
            raise ValueError('Unsupported tree manifest')
        cp_dir = self.root / 'checkpoints' / identifier(manifest['checkpoint_id'])
        if read_json(cp_dir / 'manifest.json') != manifest:
            raise Unavailable('Published manifest missing or different')
        state = read_json(cp_dir / 'agent.json')
        from minisweagent.mini_checkpoint.agent_adapter import validate
        validate(state)
        boundary = manifest['boundary']
        if boundary['kind'] != state['boundary'] or boundary['decision_cursor'] != state['completed_steps'] or boundary['model_call_count'] != state['n_calls'] or boundary['audit_cursor'] != state['next_event_sequence'] or boundary['resume_phase'] != ('terminal' if state['terminal'] else 'next_query'):
            raise ValueError('Boundary/state mismatch')
        if manifest['environment']['parent_environment_checkpoint'] != manifest['parent_checkpoint_id'] or manifest['audit']['prefix_checkpoint_id'] != manifest['parent_checkpoint_id'] or manifest['agent']['path'] != 'agent.json':
            raise ValueError('Invalid manifest dependency')
        size, sha = file_hash(cp_dir / 'agent.json', MAX_JSON)
        if (size, sha) != (manifest['agent']['size'], manifest['agent']['sha256']):
            raise Unavailable('Agent state checksum mismatch')
        for item in descriptors:
            if item['path'] != f"artifacts/{identifier(item['id'])}/payload":
                raise ValueError('Invalid artifact path')
            if read_json(self.root / 'artifacts' / item['id'] / 'descriptor.json') != item:
                raise ValueError('Artifact descriptor mismatch')
            if file_hash(self.payloads.path(item['path']), self.quota) != (item['size'], item['sha256']):
                raise Unavailable('Artifact checksum mismatch')

    def _verify_layer(self, manifest: dict, descriptors: list[dict]) -> None:
        from minisweagent.mini_checkpoint.environment import safe_path
        candidate = {v['id']: v for v in descriptors}
        env = candidate[manifest['environment']['artifact_id']]
        delta = read_json(self.payloads.path(env['path']))
        allowed = {v['id'] for v in descriptors if v['kind'] == 'pack'}
        if manifest['parent_checkpoint_id']:
            allowed.update(v['id'] for v in self.resolve_restore_plan(manifest['parent_checkpoint_id'])['artifacts'] if v['kind'] == 'pack')
        base = self.base(manifest['base_environment_id'])['filesystem']
        referenced = set()
        for name in delta['deletions']:
            safe_path(name)
        for name, value in delta['changes'].items():
            safe_path(name)
            if value['type'] not in ('file','dir','symlink','hardlink'):
                raise ValueError('Unsupported environment record')
            if value['type'] == 'hardlink':
                safe_path(value['link'])
            if value['type'] != 'file':
                continue
            ref = value.get('ref')
            if not ref:
                if base.get(name, {}).get('sha256') != value['sha256']:
                    raise ValueError('File content dependency missing')
                continue
            referenced.add(ref['pack'])
            if ref['pack'] not in allowed or ref['size'] != value['size'] or ref['sha256'] != value['sha256']:
                raise ValueError('Cross-tree or incompatible pack reference')
            artifact = candidate.get(ref['pack']) or self.artifact(ref['pack'])
            if type(ref['offset']) is not int or type(ref['size']) is not int or min(ref['offset'],ref['size']) < 0 or ref['offset']+ref['size'] > artifact['size']:
                raise ValueError('Pack range invalid')
            sha, remaining = hashlib.sha256(), ref['size']
            with self.payloads.path(artifact['path']).open('rb') as stream:
                stream.seek(ref['offset'])
                while remaining:
                    data = stream.read(min(1024**2, remaining))
                    if not data:
                        raise ValueError('Truncated object')
                    sha.update(data)
                    remaining -= len(data)
            if sha.hexdigest() != ref['sha256']:
                raise ValueError('Object digest mismatch')
        if set(manifest['archive_segments']) != referenced:
            raise ValueError('Archive dependency set mismatch')

    def publish_snapshot(self, run_id: str, owner: str, fence: int, operation: dict, state: dict, base_id: str, environment_delta: dict, pack=None, *, crash_at: str | None = None, provenance: dict | None = None) -> str:
        from minisweagent.mini_checkpoint.agent_adapter import validate
        validate(state)
        self._safe(state)
        operation = self._one('operations', operation['id'])
        if operation['status'] == 'committed':
            return operation['checkpoint_id']
        if operation['status'] != 'staging':
            raise Conflict('Cannot retry an uncommitted operation; reconcile first')
        staging = self.payloads.path(operation['staging_path'])
        run = self.get_run(run_id)
        branch = self.get_branch(run['branch_id'])
        revision_row = self._one('revisions', run['revision_id'])
        registered = self._manifest(revision_row['manifest_path'], revision_row['manifest_digest'])
        if any(registered.get(key) != value for key, value in state['revision'].items()):
            raise ValueError('Run revision and frozen state disagree')
        if 'templates' in registered and registered['templates'] != {k: state['config']['agent'][k] for k in ('system_template','instance_template')}:
            raise ValueError('Revision templates disagree with state')
        checkpoint_id = new_id()
        if run['source_checkpoint_id']:
            source_state = self.load_agent(run['source_checkpoint_id'])
            self.adapter_intervention(source_state, state['config'], state['revision'], run_id)
        if operation['expected_head']:
            ancestor = self.get_checkpoint(operation['expected_head'])
            if ancestor['resume_phase'] == 'terminal' or state['n_calls'] < ancestor['model_call_count'] or state['completed_steps'] < ancestor['decision_cursor']:
                raise ValueError('Invalid evolution from parent boundary')
            if state['next_event_sequence'] <= ancestor['audit_cursor']:
                raise Conflict('No new committed decision/audit progress; reuse the parent checkpoint')
        records = list(self.iter_run_events(run_id, run['committed_events']))
        parent_cursor = self.get_checkpoint(operation['expected_head'])['audit_cursor'] if operation['expected_head'] else 0
        if parent_cursor + len(records) != len(state['messages']) or [v['message'] for v in records] != state['messages'][parent_cursor:]:
            raise ValueError('Audit/state boundary mismatch')
        audit_raw = b''.join(canonical(value) + b'\n' for value in records)
        descriptors = [self.payloads.artifact(staging, 'environment', canonical(environment_delta)), self.payloads.artifact(staging, 'audit', audit_raw)]
        if pack and (sealed := pack.seal(self.payloads, staging)):
            descriptors.append(sealed)
        views = []
        for message in state['messages']:
            view = dict(message)
            if 'extra' in view:
                view['extra'] = {key: value for key, value in view['extra'].items() if key != 'response'}
            views.append(view)
        stored_state = state | {'messages': views}
        agent_raw = canonical(stored_state)
        if len(canonical(state)) > MAX_JSON or digest(state['config']) != run['effective_config_digest']:
            raise ValueError('State quota or run configuration mismatch')
        packs = sorted({value['ref']['pack'] for value in environment_delta['changes'].values() if 'ref' in value})
        if sum(v['size'] for v in descriptors) + len(agent_raw) > self.quota:
            raise ValueError('Checkpoint payload quota exceeded')
        last_group = None
        if operation['expected_head'] and self.get_checkpoint(operation['expected_head'])['decision_cursor'] == state['completed_steps']:
            last_group = self.manifest(operation['expected_head'])['boundary']['last_committed_action_group']
        elif state['completed_steps']:
            last_group = {'decision_cursor': state['completed_steps'], 'observation_cursor': len(state['messages']), 'actions_sha256': digest(next((m.get('extra', {}).get('actions', []) for m in reversed(state['messages']) if m.get('role') == 'assistant'), []))}
        manifest = {'schema_version': 1, 'kind': 'mini-tree-checkpoint-v1', 'checkpoint_id': checkpoint_id,
                    'parent_checkpoint_id': operation['expected_head'], 'task_instance_id': branch['task_id'],
                    'base_environment_id': base_id, 'branch_id': branch['id'], 'run_id': run_id,
                    'harness_revision_id': run['revision_id'], 'intervention_id': run['intervention_id'],
                    'boundary': {'kind': state['boundary'], 'decision_cursor': state['completed_steps'], 'model_call_count': state['n_calls'], 'audit_cursor': len(state['messages']), 'resume_phase': 'terminal' if state['terminal'] else 'next_query', 'last_committed_action_group': last_group},
                    'agent': {'path': 'agent.json', 'size': len(agent_raw), 'sha256': hashlib.sha256(agent_raw).hexdigest(), 'raw_state_sha256': digest(state)},
                    'environment': {'mode': 'delta', 'artifact_id': descriptors[0]['id'], 'parent_environment_checkpoint': operation['expected_head']},
                    'audit': {'prefix_checkpoint_id': operation['expected_head'], 'segment_id': descriptors[1]['id'], 'record_count': len(records), 'sha256': descriptors[1]['sha256']},
                    'archive_segments': packs, 'model_config_hash': digest(state['config']['model']), 'permission_profile_hash': digest({k: v for k, v in state['config']['environment'].items() if k != 'timeout'})}
        if provenance:
            manifest['provenance'] = provenance
        if crash_at == 'before_publish':
            raise InjectedCrash(crash_at)
        self.payloads.publish(staging, checkpoint_id, manifest, stored_state, descriptors)
        with self.catalog.transaction() as db:
            db.execute("UPDATE operations SET status='published',updated_at=? WHERE id=? AND status='staging'", (time.time(), operation['id']))
        if crash_at == 'after_publish':
            raise InjectedCrash(crash_at)
        known = self.cost_known(state)
        new_messages = state['messages'][self.get_checkpoint(run['source_checkpoint_id'])['audit_cursor'] if run['source_checkpoint_id'] else 0:]
        usages = [m.get('extra', {}).get('response', {}).get('usage', {}).get('total_tokens') if isinstance(m.get('extra', {}).get('response'), dict) else None for m in new_messages if m.get('role') == 'assistant']
        metrics = {'inherited_calls': run['inherited_calls'], 'continuation_calls': state['n_calls'] - run['inherited_calls'],
                   'inherited_cost': run['inherited_cost'], 'continuation_cost': state['cost'] - (run['inherited_cost'] or 0) if known and (run['inherited_cost'] is not None or not run['inherited_calls']) else None,
                   'budget_meter_cost': state['cost'], 'continuation_tokens': sum(usages) if usages and all(type(u) is int for u in usages) else None,
                   'task_seconds': state['elapsed_seconds'] - run['inherited_seconds'], 'new_payload_bytes': run['metrics'].get('new_payload_bytes', 0) + sum(v['size'] for v in descriptors) + len(agent_raw)}
        checkpoint = self.commit_checkpoint(operation['id'], owner, fence, manifest, descriptors, metrics, crash_at=crash_at)
        try:
            shutil.rmtree(staging)
        except OSError as failure:
            self.lifecycle(run_id, {'kind': 'staging_cleanup_failure', 'operation_id': operation['id'], 'error_type': type(failure).__name__})
        return checkpoint

    def _page(self, table: str, where: str, params: list, *, cursor: str | None, limit: int, order: str = 'created_at', extra_select: str = '') -> dict:
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError('Page limit must be between 1 and 200')
        if cursor:
            value = json.loads(base64.urlsafe_b64decode(cursor))
            if value['table'] != table or value['filter'] != digest([where, params]):
                raise ValueError('Cursor does not match query')
            where += (' AND ' if where else '') + f'({order}>? OR ({order}=? AND id>?))'
            params = params + [value['sort'], value['sort'], value['id']]
        query = f'SELECT {table}.*{extra_select} FROM {table}' + (' WHERE ' + where if where else '') + f' ORDER BY {order},id LIMIT ?'
        with self.catalog.connect() as db:
            rows = [dict(row) for row in db.execute(query, [*params, limit + 1])]
        next_cursor = None
        if len(rows) > limit:
            last = rows[limit - 1]
            # The filter identity excludes the keyset boundary added above.
            original = json.loads(base64.urlsafe_b64decode(cursor))['filter'] if cursor else digest([where, params])
            next_cursor = base64.urlsafe_b64encode(canonical({'table': table, 'filter': original, 'sort': last[order], 'id': last['id']})).decode()
        for row in rows:
            row.pop('owner_token', None)
        return {'items': rows[:limit], 'next_cursor': next_cursor}

    def list_batches(self, cursor=None, limit=50) -> dict:
        return self._page('batches', '', [], cursor=cursor, limit=limit)

    def list_runs(self, batch_id=None, task_id=None, status=None, cursor=None, limit=50) -> dict:
        clauses, values = [], []
        for key, value in (('batch_id', batch_id), ('status', status)):
            if value is not None:
                clauses.append(key + '=?')
                values.append(value)
        if task_id:
            clauses.append('branch_id IN (SELECT id FROM branches WHERE task_id=?)')
            values.append(task_id)
        return self._page('runs', ' AND '.join(clauses), values, cursor=cursor, limit=limit)

    def children(self, checkpoint_id: str, cursor=None, limit=100) -> dict:
        self.get_checkpoint(checkpoint_id)
        return self._page('checkpoints', 'parent_id=?', [checkpoint_id], cursor=cursor, limit=limit)

    def ancestors(self, checkpoint_id: str, limit: int = 100) -> list[dict]:
        if not 1 <= limit <= 10000:
            raise ValueError('Invalid ancestor limit')
        result, seen = [], set()
        while checkpoint_id and len(result) < limit:
            if checkpoint_id in seen:
                raise ValueError('Checkpoint parent cycle')
            seen.add(checkpoint_id)
            row = self.get_checkpoint(checkpoint_id)
            result.append(row)
            checkpoint_id = row['parent_id']
        return result

    def _chain(self, checkpoint_id: str) -> list[dict]:
        rows = self.ancestors(checkpoint_id, 10000)
        if rows[-1]['parent_id']:
            raise ValueError('Ancestry depth limit reached')
        rows.reverse()
        return rows

    def iter_run_events(self, run_id: str, after_seq: int = 0):
        if self.get_run(run_id)['event_count'] == 0:
            return
        path = self.root / 'runs' / identifier(run_id) / 'events.jsonl'
        with self.catalog.connect() as db:
            rows = db.execute('SELECT * FROM event_offsets WHERE run_id=? AND local_seq>=? ORDER BY local_seq', (run_id, after_seq))
            with path.open('rb') as stream:
                for row in rows:
                    stream.seek(row['offset'])
                    raw = stream.read(row['length'])
                    if len(raw) != row['length'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
                        raise Unavailable('Run audit record corrupted')
                    yield json.loads(raw)

    def list_events(self, run_id: str, after_seq: int = -1, limit: int = 200) -> dict:
        if not 1 <= limit <= 200 or after_seq < -1:
            raise ValueError('Invalid event pagination')
        self.get_run(run_id)
        items, size = [], 0
        for value in self.iter_run_events(run_id, after_seq + 1):
            length = len(canonical(value))
            if size + length > 4 * 1024**2:
                if not items:
                    raise ValueError('Event exceeds response quota; use sealed artifact download')
                break
            if len(items) == limit:
                break
            items.append(value)
            size += length
        return {'items': items, 'next_cursor': items[-1]['local_seq'] if items else after_seq}

    def _logical_iter(self, checkpoint_id: str):
        count = 0
        for row in self._chain(checkpoint_id):
            manifest = self.manifest(row['id'], audit_only=True)
            if manifest['audit']['prefix_checkpoint_id'] != row['parent_id']:
                raise Unavailable('Audit ancestry mismatch')
            artifact = self.artifact(manifest['audit']['segment_id'])
            records = 0
            sha = hashlib.sha256()
            with self.payloads.path(artifact['path']).open('rb') as stream:
                while line := stream.readline(MAX_JSON + 1):
                    if len(line) > MAX_JSON:
                        raise Unavailable('Oversized audit record')
                    sha.update(line)
                    value = json.loads(line)
                    if value['message_index'] != count or value['id'] != f"{value['source_run_id']}:{value['local_seq']}":
                        raise Unavailable('Audit sequence mismatch')
                    count += 1
                    records += 1
                    yield value
            if sha.hexdigest() != artifact['sha256']:
                self._mark_artifact(artifact['id'], 'corrupt')
                raise Unavailable('Audit checksum mismatch')
            if records != manifest['audit']['record_count'] or count != row['audit_cursor']:
                raise Unavailable('Audit segment count mismatch')

    def logical_events(self, checkpoint_id: str, cursor: int = -1, limit: int = 200) -> dict:
        if not 1 <= limit <= 200 or cursor < -1:
            raise ValueError('Invalid logical event pagination')
        result, total = [], 0
        for checkpoint in self._chain(checkpoint_id):
            if checkpoint['audit_cursor'] <= cursor + 1:
                continue
            manifest = self.manifest(checkpoint['id'], audit_only=True)
            artifact = self.artifact(manifest['audit']['segment_id'])
            with self.catalog.connect() as db, self.payloads.path(artifact['path']).open('rb') as stream:
                rows = db.execute('SELECT * FROM artifact_events WHERE artifact_id=? AND message_index>? ORDER BY ordinal LIMIT ?', (artifact['id'], cursor, limit - len(result)))
                for row in rows:
                    if total + row['length'] > 4 * 1024**2:
                        if not result:
                            raise ValueError('Event exceeds response quota')
                        return {'items': result, 'next_cursor': result[-1]['message_index'], 'checkpoint_id': checkpoint_id}
                    stream.seek(row['offset'])
                    raw = stream.read(row['length'])
                    if len(raw) != row['length'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
                        self._mark_artifact(artifact['id'], 'corrupt')
                        raise Unavailable('Corrupt audit segment')
                    value = json.loads(raw)
                    result.append(value)
                    total += len(raw)
            if len(result) == limit:
                break
        return {'items': result, 'next_cursor': result[-1]['message_index'] if result else cursor, 'checkpoint_id': checkpoint_id}

    def load_agent(self, checkpoint_id: str) -> dict:
        manifest = self.manifest(checkpoint_id)
        path = self.root / 'checkpoints' / identifier(checkpoint_id) / 'agent.json'
        if file_hash(path, MAX_JSON) != (manifest['agent']['size'], manifest['agent']['sha256']):
            self._mark_checkpoint(checkpoint_id, 'corrupt')
            raise Unavailable('Agent state corrupted')
        state = read_json(path)
        messages, size = [], 0
        for event in self._logical_iter(checkpoint_id):
            size += len(canonical(event['message']))
            if size > MAX_JSON:
                raise ValueError('Hydrated state quota exceeded')
            messages.append(event['message'])
        state['messages'] = messages
        if digest(state) != manifest['agent']['raw_state_sha256']:
            self._mark_checkpoint(checkpoint_id, 'corrupt')
            raise Unavailable('Hydrated state checksum mismatch')
        return state

    def resolve_restore_plan(self, checkpoint_id: str, *, verify: bool = False) -> dict:
        chain = self._chain(checkpoint_id)
        artifacts = {}
        first = chain[0]
        base = self.base(first['base_id'])
        for row in chain:
            if row['availability'] not in AVAILABLE or row['task_id'] != first['task_id'] or row['base_id'] != first['base_id']:
                raise Unavailable('Unavailable or incompatible ancestor')
            manifest = self.manifest(row['id'])
            if manifest['environment']['parent_environment_checkpoint'] != row['parent_id'] or manifest['audit']['prefix_checkpoint_id'] != row['parent_id']:
                raise Unavailable('Physical/logical parent mismatch')
            for key in [manifest['environment']['artifact_id'], manifest['audit']['segment_id'], *manifest['archive_segments']]:
                artifact = self.artifact(key)
                artifacts[key] = artifact
                if verify:
                    try:
                        actual = file_hash(self.payloads.path(artifact['path']), self.quota)
                    except FileNotFoundError:
                        self._mark_artifact(key, 'unavailable')
                        raise Unavailable('Missing artifact') from None
                    if actual != (artifact['size'], artifact['sha256']):
                        self._mark_artifact(key, 'corrupt')
                        raise Unavailable('Corrupt artifact')
            if verify:
                agent_path = self.root / 'checkpoints' / row['id'] / 'agent.json'
                try:
                    actual = file_hash(agent_path, MAX_JSON)
                except FileNotFoundError:
                    self._mark_checkpoint(row['id'], 'unavailable')
                    raise Unavailable('Missing agent state') from None
                if actual != (manifest['agent']['size'], manifest['agent']['sha256']):
                    self._mark_checkpoint(row['id'], 'corrupt')
                    raise Unavailable('Corrupt agent state')
        return {'checkpoint_id': checkpoint_id, 'base_environment_id': first['base_id'], 'base_contract': base['contract'], 'checkpoint_ids': [v['id'] for v in chain], 'artifacts': list(artifacts.values()), 'resume_phase': chain[-1]['resume_phase'], 'verified': verify}

    def environment(self, checkpoint_id: str) -> dict:
        plan = self.resolve_restore_plan(checkpoint_id)
        result = dict(self.base(plan['base_environment_id'])['filesystem'])
        for key in plan['checkpoint_ids']:
            delta = self.read_artifact_json(self.manifest(key)['environment']['artifact_id'])
            for name in delta['deletions']:
                from minisweagent.mini_checkpoint.environment import safe_path
                safe_path(name)
                result.pop(name, None)
            for name, value in delta['changes'].items():
                from minisweagent.mini_checkpoint.environment import safe_path
                safe_path(name)
                result[name] = value
        return result

    def _mark_checkpoint(self, checkpoint_id: str, availability: str) -> None:
        with self.catalog.transaction() as db:
            db.execute('WITH RECURSIVE affected(id) AS (SELECT ? UNION SELECT c.id FROM checkpoints c JOIN affected a ON c.parent_id=a.id) UPDATE checkpoints SET availability=? WHERE id IN affected', (checkpoint_id, availability))

    def _mark_artifact(self, artifact_id: str, availability: str) -> None:
        with self.catalog.transaction() as db:
            db.execute('UPDATE artifacts SET availability=? WHERE id=?', (availability, artifact_id))
            db.execute('WITH RECURSIVE affected(id) AS (SELECT checkpoint_id FROM checkpoint_artifacts WHERE artifact_id=? UNION SELECT c.id FROM checkpoints c JOIN affected a ON c.parent_id=a.id) UPDATE checkpoints SET availability=? WHERE id IN affected', (artifact_id, availability))

    def find_step(self, branch_id: str, *, after_step: int | None = None, before_step: int | None = None) -> dict:
        if (after_step is None) == (before_step is None):
            raise ValueError('Specify exactly one of after-step or before-step')
        decision = after_step if after_step is not None else before_step - 1
        if decision < 0:
            raise ValueError('No boundary before the first decision')
        branch = self.get_branch(branch_id)
        rows = [row for row in self._chain(branch['head_checkpoint_id']) if row['decision_cursor'] == decision and row['boundary_kind'] == ('initial' if decision == 0 else 'after_step')]
        if len(rows) != 1:
            raise ValueError('No unique saved boundary; select checkpoint ID explicitly')
        return rows[0]

    def evaluate(self, run_id: str, verifier_digest: str, status: str, score: dict, *, checkpoint_id: str | None = None, evidence: Path | None = None) -> str:
        self._safe(score)
        if len(canonical(score)) > 1024**2:
            raise ValueError('Evaluation summary quota exceeded')
        key, artifact = new_id(), None
        run = self.get_run(run_id)
        if checkpoint_id and self.get_checkpoint(checkpoint_id)['run_id'] != run_id:
            raise ValueError('Evaluation checkpoint/run mismatch')
        if evidence:
            operation_id = new_id()
            staging = self.payloads.stage(operation_id)
            artifact = self.payloads.artifact(staging, 'evaluation-evidence', evidence)
            target = self.root / 'artifacts' / artifact['id']
            target.parent.mkdir(exist_ok=True)
            os.rename(staging / 'artifacts' / artifact['id'], target)
            fsync_dir(target.parent)
        with self.catalog.transaction() as db:
            if artifact:
                db.execute('INSERT INTO artifacts VALUES(?,?,?,?,?,?,?)', (artifact['id'], artifact['kind'], artifact['size'], artifact['sha256'], artifact['path'], 'local', time.time()))
            db.execute('INSERT INTO evaluations VALUES(?,?,?,?,?,?,?,?)', (key, run['id'], checkpoint_id, verifier_digest, status, json.dumps(score), artifact['id'] if artifact else None, time.time()))
        return key

    def comparison_pair(self, batch_id: str, source_checkpoint_id: str, repetition_index: int, control_id: str, candidate_id: str) -> str:
        control, candidate = self.get_run(control_id), self.get_run(candidate_id)
        if control_id == candidate_id or any(r['batch_id'] != batch_id or r['source_checkpoint_id'] != source_checkpoint_id for r in (control, candidate)):
            raise ValueError('Comparison must share batch and source, with distinct attempts')
        spec_row = self._one('batches', batch_id)
        spec = self._manifest(spec_row['spec_path'], spec_row['spec_digest'])
        if not 0 <= repetition_index < spec['repetitions']:
            raise ValueError('Invalid repetition index')
        key = new_id()
        with self.catalog.transaction() as db:
            db.execute('INSERT INTO comparison_pairs VALUES(?,?,?,?,?,?)', (key, batch_id, source_checkpoint_id, repetition_index, control_id, candidate_id))
        return key

    def compare_runs(self, control_id: str, candidate_id: str) -> dict:
        rows = [self.get_run(key) for key in (control_id, candidate_id)]
        if rows[0]['source_checkpoint_id'] != rows[1]['source_checkpoint_id']:
            raise ValueError('Comparison starts at different checkpoints')
        result = {'source_checkpoint_id': rows[0]['source_checkpoint_id'], 'scope': 'continuation from this source only; not a whole-task improvement estimate', 'runs': []}
        with self.catalog.connect() as db:
            for row in rows:
                evaluations = [dict(v) for v in db.execute('SELECT * FROM evaluations WHERE run_id=? ORDER BY created_at,id', (row['id'],))]
                for evaluation in evaluations:
                    evaluation['score'] = json.loads(evaluation.pop('score_json'))
                result['runs'].append({'run_id': row['id'], 'status': row['status'], 'inherited_calls': row['inherited_calls'], 'inherited_cost': row['inherited_cost'], 'metrics': row['metrics'], 'evaluations': evaluations})
        return result

    def register_resource(self, run_id: str, owner: str, fence: int, identity: dict) -> str:
        key = new_id()
        with self.catalog.transaction() as db:
            self._owner(db, run_id, owner, fence)
            db.execute('INSERT INTO resources VALUES(?,?,?,?,?)', (key, run_id, 'docker', json.dumps(identity), 'owned'))
        return key

    def release_resource(self, resource_id: str) -> None:
        with self.catalog.transaction() as db:
            db.execute("UPDATE resources SET status='released' WHERE id=?", (resource_id,))

    @staticmethod
    def differences(before: object, after: object, prefix: str = '') -> dict:
        if before == after:
            return {}
        if isinstance(before, dict) and isinstance(after, dict):
            result = {}
            for key in before.keys() | after.keys():
                result.update(Repository.differences(before.get(key), after.get(key), prefix + ('.' if prefix else '') + key))
            return result
        return {prefix: {'before': before, 'after': after}}

    def adapter_intervention(self, source_state: dict, actual_config: dict, actual_revision: dict, run_id: str) -> dict | None:
        changes = self.differences({'config': source_state['config'], 'revision': source_state['revision']}, {'config': actual_config, 'revision': actual_revision})
        run = self.get_run(run_id)
        if not changes:
            return None
        if not run['intervention_id']:
            raise Conflict('Configuration drift without intervention')
        row = self._one('interventions', run['intervention_id'])
        value = read_json(self.payloads.path(row['provenance_path']))
        if digest(value['changes']) != row['allowed_changes_digest'] or value['changes'] != changes:
            raise Conflict('Intervention does not exactly match actual changes')
        legacy = {}
        for key, after in (('config', actual_config), ('revision', actual_revision)):
            if source_state[key] != after:
                legacy[key] = {'before': source_state[key], 'after': after}
        return {'changes': legacy}
