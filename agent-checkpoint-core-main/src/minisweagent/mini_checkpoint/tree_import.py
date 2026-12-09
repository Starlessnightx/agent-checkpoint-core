"""Explicit, data-only import from the previous joined JSON store. Source is never modified."""
import tempfile
import time
from pathlib import Path

from minisweagent.mini_checkpoint.coordinator import Store
from minisweagent.mini_checkpoint.repository import Repository, Conflict
from minisweagent.mini_checkpoint.storage import atomic_json, digest
from minisweagent.mini_checkpoint.tree_storage import SegmentPack


def import_legacy(repo: Repository, source: Path, checkpoint_id: str, *, name: str = 'legacy', dataset_revision: str = 'legacy-unversioned', verifier_digest: str = 'unknown') -> dict:
    legacy = Store(source)
    legacy.verify(checkpoint_id)
    ids, cursor = [], checkpoint_id
    while cursor:
        ids.append(cursor)
        cursor = legacy.record('nodes', cursor)['parent_checkpoint_id']
    ids.reverse()
    root_id, converted, run_ids = ids[0], {}, set()
    refs = {}
    for old_id in ids:
        with repo.catalog.connect() as db:
            existing = db.execute('SELECT checkpoint_id FROM legacy_checkpoints WHERE legacy_id=?', (old_id,)).fetchone()
        if existing:
            converted[old_id] = existing['checkpoint_id']
            continue
        old = legacy.record('nodes', old_id)
        state = old['agent_state']
        parent = converted.get(old['parent_checkpoint_id'])
        if parent:
            task = repo.get_checkpoint(parent)['task_id']
        else:
            task = repo.create_task(name, dataset_revision, digest(state['extra_template_vars'].get('task', '')), verifier_digest)
        revision_data = state['revision'] | {'templates': {k: state['config']['agent'][k] for k in ('system_template','instance_template')}}
        rev = repo.create_revision(revision_data)
        old_base = legacy.record('bases', old['base_environment_id'])
        base = repo.create_base(old_base['environment'], old_base['manifest'])
        branch_key, run_key = digest([root_id, old['branch_id']]), digest([root_id, old['run_id']])
        with repo.catalog.connect() as db:
            mapped_branch = db.execute('SELECT branch_id FROM legacy_branches WHERE external_key=?', (branch_key,)).fetchone()
            mapped_run = db.execute('SELECT run_id FROM legacy_runs WHERE external_key=?', (run_key,)).fetchone()
        if mapped_branch:
            branch = mapped_branch['branch_id']
            if repo.get_branch(branch)['head_checkpoint_id'] != parent:
                raise Conflict('Legacy branch diverges; import it into a separate repository')
        else:
            from minisweagent.mini_checkpoint.tree_cli import batch_spec
            spec = batch_spec(task, rev, state['config'], source=parent, verifier=verifier_digest)
            if parent:
                spec['baseline_revision_id'] = repo.get_checkpoint(parent)['revision_id']
            batch = repo.create_batch(name + ':' + old['branch_id'], spec)
            branch = repo.fork(parent, old['branch_id'], batch, task, base_id=base)
            with repo.catalog.transaction() as db:
                db.execute('INSERT INTO legacy_branches VALUES(?,?)', (branch_key, branch))
        if mapped_run:
            run = repo._one('runs', mapped_run['run_id'])
            if run['effective_config_digest'] != digest(state['config']) or run['revision_id'] != rev:
                raise Conflict('Legacy execution changed code/config inside one run; explicit migration required')
            with repo.catalog.transaction() as db:
                db.execute("UPDATE runs SET status='restoring',heartbeat_at=? WHERE id=?", (time.time(), run['id']))
                db.execute('UPDATE branches SET active_run_id=?,fencing_token=? WHERE id=?', (run['id'], run['fencing_token'], branch))
            run['status'] = 'restoring'
        else:
            intervention = None
            if parent:
                before = repo.load_agent(parent)
                changes = repo.differences({'config': before['config'], 'revision': before['revision']}, {'config': state['config'], 'revision': state['revision']})
                if changes:
                    intervention = repo.create_intervention(repo.get_checkpoint(parent)['revision_id'], rev, changes, 'Preserved legacy checkpoint intervention')
            if intervention:
                batch_id = repo.get_branch(branch)['batch_id']
                batch_row = repo._one('batches', batch_id)
                design = repo._manifest(batch_row['spec_path'], batch_row['spec_digest'])
                if batch_row['design_status'] == 'draft':
                    design['intervention_ids'].append(intervention)
                    repo.update_batch(batch_id, design)
            run = repo.start_run(branch, rev, digest(state['config']), intervention_id=intervention, tail_policy='discard-in-isolated-clone', _importing=True)
            with repo.catalog.transaction() as db:
                db.execute('INSERT INTO legacy_runs VALUES(?,?)', (run_key, run['id']))
        run_ids.add(run['id'])
        inherited = repo.get_checkpoint(run['source_checkpoint_id'])['audit_cursor'] if run['source_checkpoint_id'] else 0
        have = inherited + repo.get_run(run['id'])['event_count']
        if have > len(state['messages']):
            raise Conflict('Legacy import audit tail differs')
        repo.append_events(run['id'], run['owner_token'], state['messages'][have:], inherited_cursor=inherited)
        if parent:
            old_parent = legacy.record('nodes', old['parent_checkpoint_id'])['environment']
            new_parent = repo.environment(parent)
            for path, value in old_parent.items():
                if 'ref' in value and 'ref' in new_parent[path]:
                    refs[digest(value['ref'])] = new_parent[path]['ref']
        else:
            new_parent = old_base['manifest']
        op = repo.begin_operation(run['id'], run['owner_token'], run['fencing_token'], digest({'legacy': old_id}))
        staging = repo.payloads.stage(op['id'])
        pack, current = SegmentPack(repo, staging), {}
        from minisweagent.mini_checkpoint.storage import Pack
        old_pack = Pack(legacy.root, old['branch_id'], legacy.quota)
        for path, value in old['environment'].items():
            item = dict(value)
            if 'ref' in item:
                key = digest(item['ref'])
                if key not in refs:
                    with tempfile.TemporaryFile() as data:
                        old_pack.verify(item['ref'], data)
                        data.seek(0)
                        refs[key] = pack.add(data, item['ref']['size'], [])
                item['ref'] = refs[key]
            current[path] = item
        delta = {'schema': 'mini-tree-env-v1', 'changes': {path: value for path, value in current.items() if new_parent.get(path) != value}, 'deletions': sorted(set(new_parent) - set(current))}
        cp = repo.publish_snapshot(run['id'], run['owner_token'], run['fencing_token'], op, state, base, delta, pack, provenance={'legacy_checkpoint_id': old_id, 'legacy_run_id': old['run_id'], 'legacy_root_id': root_id})
        converted[old_id] = cp
        repo.finish_run(run['id'], run['owner_token'], run['fencing_token'], 'completed', {'imported_history': True, 'legacy_run_id': old['run_id']})
        with repo.catalog.transaction() as db:
            db.execute("UPDATE branches SET status='imported' WHERE id=?", (branch,))
        atomic_json(repo.root / 'runs' / run['id'] / 'provenance.json', {'legacy_run_id': old['run_id'], 'legacy_root_id': root_id, 'data_only_import': True})
    target = converted[checkpoint_id]
    repo.resolve_restore_plan(target, verify=True)
    return {'checkpoint_id': target, 'legacy_checkpoint_id': checkpoint_id, 'mapping': converted, 'run_ids': sorted(run_ids), 'source_modified': False, 'model_queries': 0}
