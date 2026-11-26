# Tree catalog implementation plan

Keep the existing JSON Store/CLI readable and unchanged by default. Add a separate
Repository and tree CLI; legacy import copies verified dependencies and never rewrites
the original store. SQLite is local-only WAL metadata, payloads are filesystem objects.

Files: catalog.py, repository.py, tree_storage.py, tree_coordinator.py, tree_cli.py,
server.py, DefaultAgent optional audit/query hooks, CLI subcommand registration,
new offline/Docker tests and this documentation. No evaluator/task changes.

Implement IDs/FKs/stable paging and experiment metadata, durable per-operation payload
publication with fencing/CAS/cancellation, suffix-only run journals and sealed audit
segments, immutable run-private pack segments, reconcile/retention/pins, dependency
export/backup, controlled new-container execution. Reuse DockerIO and state adapters.

Validate with actual files/SQLite and scripted models; no mocks or paid model required
for storage fault injection. Verify import against an existing real Science trajectory.
Optional localhost HTTP is read-only. Distributed shared WAL and remote-only deletion
are outside the local first version. No claim of exactly-once tool side effects.
