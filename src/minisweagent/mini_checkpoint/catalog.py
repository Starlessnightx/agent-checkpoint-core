"""Local SQLite catalog. Payloads remain in immutable filesystem artifacts."""
import contextlib
import sqlite3
from pathlib import Path
from minisweagent.mini_checkpoint.storage import locked

SCHEMA = '''
CREATE TABLE revisions(id TEXT PRIMARY KEY, git_commit TEXT, source_digest TEXT NOT NULL, dependency_digest TEXT NOT NULL, config_digest TEXT NOT NULL, manifest_digest TEXT NOT NULL UNIQUE, manifest_path TEXT NOT NULL);
CREATE TABLE bases(id TEXT PRIMARY KEY, manifest_digest TEXT NOT NULL, contract_digest TEXT NOT NULL UNIQUE, platform TEXT NOT NULL, availability TEXT NOT NULL, manifest_path TEXT NOT NULL);
CREATE TABLE tasks(id TEXT PRIMARY KEY, dataset_revision TEXT NOT NULL, instance_key TEXT NOT NULL, instruction_digest TEXT NOT NULL, verifier_digest TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE batches(id TEXT PRIMARY KEY, name TEXT NOT NULL, spec_digest TEXT NOT NULL, spec_path TEXT NOT NULL, created_at REAL NOT NULL, design_status TEXT NOT NULL CHECK(design_status IN ('draft','frozen')));
CREATE TABLE batch_tasks(batch_id TEXT REFERENCES batches(id) ON DELETE RESTRICT,task_id TEXT REFERENCES tasks(id) ON DELETE RESTRICT,PRIMARY KEY(batch_id,task_id));
CREATE TABLE interventions(id TEXT PRIMARY KEY, source_revision_id TEXT REFERENCES revisions(id) ON DELETE RESTRICT, target_revision_id TEXT REFERENCES revisions(id) ON DELETE RESTRICT, allowed_changes_digest TEXT NOT NULL, provenance_path TEXT NOT NULL);
CREATE TABLE branches(id TEXT PRIMARY KEY,name TEXT NOT NULL,batch_id TEXT NOT NULL REFERENCES batches(id) ON DELETE RESTRICT,task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,base_id TEXT REFERENCES bases(id) ON DELETE RESTRICT,fork_checkpoint_id TEXT REFERENCES checkpoints(id) ON DELETE RESTRICT,head_checkpoint_id TEXT REFERENCES checkpoints(id) ON DELETE RESTRICT,generation INTEGER NOT NULL DEFAULT 0,status TEXT NOT NULL DEFAULT 'retained',fencing_token INTEGER NOT NULL DEFAULT 0,active_run_id TEXT REFERENCES runs(id) ON DELETE RESTRICT,created_at REAL NOT NULL);
CREATE TABLE runs(id TEXT PRIMARY KEY,branch_id TEXT NOT NULL REFERENCES branches(id) ON DELETE RESTRICT,batch_id TEXT NOT NULL REFERENCES batches(id) ON DELETE RESTRICT,source_checkpoint_id TEXT REFERENCES checkpoints(id) ON DELETE RESTRICT,revision_id TEXT NOT NULL REFERENCES revisions(id) ON DELETE RESTRICT,effective_config_digest TEXT NOT NULL,intervention_id TEXT REFERENCES interventions(id) ON DELETE RESTRICT,attempt_index INTEGER NOT NULL,status TEXT NOT NULL,owner_token TEXT NOT NULL,fencing_token INTEGER NOT NULL,heartbeat_at REAL NOT NULL,created_at REAL NOT NULL,last_checkpoint_id TEXT REFERENCES checkpoints(id) ON DELETE RESTRICT,event_count INTEGER NOT NULL DEFAULT 0,committed_events INTEGER NOT NULL DEFAULT 0,inherited_calls INTEGER NOT NULL DEFAULT 0,inherited_cost REAL,inherited_seconds REAL NOT NULL DEFAULT 0,metrics_json TEXT NOT NULL DEFAULT '{}',tail_policy TEXT NOT NULL);
CREATE TABLE checkpoints(id TEXT PRIMARY KEY,parent_id TEXT REFERENCES checkpoints(id) ON DELETE RESTRICT,run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,branch_id TEXT NOT NULL REFERENCES branches(id) ON DELETE RESTRICT,task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,base_id TEXT NOT NULL REFERENCES bases(id) ON DELETE RESTRICT,revision_id TEXT NOT NULL REFERENCES revisions(id) ON DELETE RESTRICT,decision_cursor INTEGER NOT NULL,model_call_count INTEGER NOT NULL,audit_cursor INTEGER NOT NULL,boundary_kind TEXT NOT NULL,resume_phase TEXT NOT NULL,manifest_digest TEXT NOT NULL,manifest_path TEXT NOT NULL,created_at REAL NOT NULL,availability TEXT NOT NULL);
CREATE TABLE artifacts(id TEXT PRIMARY KEY,kind TEXT NOT NULL,size INTEGER NOT NULL,sha256 TEXT NOT NULL,path TEXT NOT NULL,availability TEXT NOT NULL,created_at REAL NOT NULL);
CREATE TABLE checkpoint_artifacts(checkpoint_id TEXT NOT NULL REFERENCES checkpoints(id) ON DELETE RESTRICT,artifact_id TEXT NOT NULL REFERENCES artifacts(id) ON DELETE RESTRICT,role TEXT NOT NULL,PRIMARY KEY(checkpoint_id,artifact_id,role));
CREATE TABLE evaluations(id TEXT PRIMARY KEY,run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,checkpoint_id TEXT REFERENCES checkpoints(id) ON DELETE RESTRICT,verifier_digest TEXT NOT NULL,status TEXT NOT NULL,score_json TEXT NOT NULL,evidence_artifact_id TEXT REFERENCES artifacts(id) ON DELETE RESTRICT,created_at REAL NOT NULL);
CREATE TABLE comparison_pairs(id TEXT PRIMARY KEY,batch_id TEXT NOT NULL REFERENCES batches(id) ON DELETE RESTRICT,source_checkpoint_id TEXT NOT NULL REFERENCES checkpoints(id) ON DELETE RESTRICT,repetition_index INTEGER NOT NULL,control_run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,candidate_run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT);
CREATE TABLE pins(id TEXT PRIMARY KEY,target_kind TEXT NOT NULL,target_id TEXT NOT NULL,reason TEXT NOT NULL,created_at REAL NOT NULL);
CREATE TABLE operations(id TEXT PRIMARY KEY,run_id TEXT REFERENCES runs(id) ON DELETE RESTRICT,kind TEXT NOT NULL,status TEXT NOT NULL,staging_path TEXT NOT NULL,checkpoint_id TEXT REFERENCES checkpoints(id) ON DELETE RESTRICT,request_digest TEXT,expected_head TEXT,expected_generation INTEGER,error_kind TEXT,started_at REAL NOT NULL,updated_at REAL NOT NULL);
CREATE TABLE event_offsets(run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,local_seq INTEGER NOT NULL,offset INTEGER NOT NULL,length INTEGER NOT NULL,sha256 TEXT NOT NULL,PRIMARY KEY(run_id,local_seq));
CREATE TABLE batch_sources(batch_id TEXT NOT NULL REFERENCES batches(id) ON DELETE RESTRICT,checkpoint_id TEXT NOT NULL REFERENCES checkpoints(id) ON DELETE RESTRICT,PRIMARY KEY(batch_id,checkpoint_id));
CREATE TABLE artifact_events(artifact_id TEXT NOT NULL REFERENCES artifacts(id) ON DELETE RESTRICT,ordinal INTEGER NOT NULL,message_index INTEGER NOT NULL,offset INTEGER NOT NULL,length INTEGER NOT NULL,sha256 TEXT NOT NULL,PRIMARY KEY(artifact_id,ordinal));
CREATE INDEX artifact_events_cursor ON artifact_events(artifact_id,message_index);
CREATE TABLE legacy_checkpoints(legacy_id TEXT PRIMARY KEY,checkpoint_id TEXT NOT NULL UNIQUE REFERENCES checkpoints(id) ON DELETE RESTRICT);
CREATE TABLE legacy_runs(external_key TEXT PRIMARY KEY,run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT);
CREATE TABLE legacy_branches(external_key TEXT PRIMARY KEY,branch_id TEXT NOT NULL REFERENCES branches(id) ON DELETE RESTRICT);
CREATE TABLE resources(id TEXT PRIMARY KEY,run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,kind TEXT NOT NULL,identity_json TEXT NOT NULL,status TEXT NOT NULL);
CREATE INDEX cp_parent ON checkpoints(parent_id);
CREATE INDEX cp_branch_created ON checkpoints(branch_id,created_at,id);
CREATE INDEX cp_run_cursor ON checkpoints(run_id,decision_cursor,id);
CREATE INDEX branches_batch_task ON branches(batch_id,task_id);
CREATE INDEX runs_batch ON runs(batch_id,created_at,id);
CREATE INDEX eval_run ON evaluations(run_id);
CREATE INDEX artifact_sha ON artifacts(sha256);
CREATE TRIGGER immutable_checkpoint BEFORE UPDATE OF parent_id,run_id,branch_id,task_id,base_id,revision_id,decision_cursor,model_call_count,audit_cursor,boundary_kind,resume_phase,manifest_digest,manifest_path ON checkpoints BEGIN SELECT RAISE(ABORT,'immutable checkpoint'); END;
CREATE TRIGGER immutable_branch_origin BEFORE UPDATE OF batch_id,task_id,fork_checkpoint_id ON branches BEGIN SELECT RAISE(ABORT,'immutable branch origin'); END;
CREATE TRIGGER immutable_run_origin BEFORE UPDATE OF branch_id,batch_id,source_checkpoint_id,revision_id,effective_config_digest,intervention_id,owner_token,fencing_token,attempt_index,tail_policy ON runs BEGIN SELECT RAISE(ABORT,'immutable run origin'); END;
CREATE TRIGGER immutable_evaluation BEFORE UPDATE ON evaluations BEGIN SELECT RAISE(ABORT,'immutable evaluation'); END;
'''

IMMUTABLE = """
CREATE TRIGGER IF NOT EXISTS immutable_revision BEFORE UPDATE ON revisions BEGIN SELECT RAISE(ABORT,'immutable revision'); END;
CREATE TRIGGER IF NOT EXISTS immutable_base_identity BEFORE UPDATE OF manifest_digest,contract_digest,platform,manifest_path ON bases BEGIN SELECT RAISE(ABORT,'immutable base'); END;
CREATE TRIGGER IF NOT EXISTS immutable_task BEFORE UPDATE ON tasks BEGIN SELECT RAISE(ABORT,'immutable task'); END;
CREATE TRIGGER IF NOT EXISTS immutable_intervention BEFORE UPDATE ON interventions BEGIN SELECT RAISE(ABORT,'immutable intervention'); END;
CREATE TRIGGER IF NOT EXISTS immutable_artifact_identity BEFORE UPDATE OF kind,size,sha256,path,created_at ON artifacts BEGIN SELECT RAISE(ABORT,'immutable artifact'); END;
CREATE TRIGGER IF NOT EXISTS immutable_pair BEFORE UPDATE ON comparison_pairs BEGIN SELECT RAISE(ABORT,'immutable comparison'); END;
CREATE TRIGGER IF NOT EXISTS frozen_batch BEFORE UPDATE OF spec_digest,spec_path,design_status ON batches WHEN OLD.design_status='frozen' AND (NEW.spec_digest!=OLD.spec_digest OR NEW.spec_path!=OLD.spec_path OR NEW.design_status!='frozen') BEGIN SELECT RAISE(ABORT,'frozen batch'); END;
CREATE TRIGGER IF NOT EXISTS immutable_batch_time BEFORE UPDATE OF created_at ON batches BEGIN SELECT RAISE(ABORT,'immutable ordering key'); END;
CREATE TRIGGER IF NOT EXISTS immutable_run_time BEFORE UPDATE OF created_at ON runs BEGIN SELECT RAISE(ABORT,'immutable ordering key'); END;
CREATE TRIGGER IF NOT EXISTS immutable_checkpoint_time BEFORE UPDATE OF created_at ON checkpoints BEGIN SELECT RAISE(ABORT,'immutable ordering key'); END;
CREATE TRIGGER IF NOT EXISTS immutable_branch_base BEFORE UPDATE OF base_id ON branches WHEN OLD.base_id IS NOT NULL AND NEW.base_id IS NOT OLD.base_id BEGIN SELECT RAISE(ABORT,'immutable branch base'); END;
"""



class Catalog:
    def __init__(self, root: Path):
        self.path = root / 'catalog.sqlite'
        with locked(root / 'catalog-init'):
            self._initialize()

    def _initialize(self):
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version == 0:
                db.executescript('BEGIN EXCLUSIVE;\n' + SCHEMA + IMMUTABLE + '\nPRAGMA user_version=2;\nCOMMIT;')
            elif version == 1:
                db.executescript('BEGIN EXCLUSIVE;\n' + IMMUTABLE + '\nPRAGMA user_version=2;\nCOMMIT;')
            elif version != 2:
                raise ValueError('Unsupported catalog version')

    @contextlib.contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA synchronous=FULL')
        try:
            yield db
        finally:
            db.close()

    @contextlib.contextmanager
    def transaction(self):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise
