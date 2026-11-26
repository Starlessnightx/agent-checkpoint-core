# mini-checkpoint-v1 data contract

All records are canonical UTF-8 JSON and use SHA-256. Node IDs hash the node body
before adding `checkpoint_id`; the on-disk envelope separately hashes the complete
body. Parents are explicit immutable IDs; directory order is never used for ancestry.

A node contains parent_checkpoint_id, run_id, branch_id, boundary, completed_steps,
next_decision_cursor, base_environment_id, agent_state/ref, environment/ref, audit/ref,
harness_revision, model_config_hash, intervention, timing and memory/storage metrics.

Agent state includes messages, extra_template_vars, n_calls, cost,
n_consecutive_format_errors, elapsed_seconds, completed_steps, next_decision_cursor,
next_event_sequence, terminal, submission, config, model_state, revision and budget_policy.
The model config is sanitized, but task history is not silently rewritten: known secret
values cause refusal. Original raw responses remain in messages.extra. Audit records
contain a suffix with start/next event sequence and the parent's audit reference.
The immutable ancestor chain provides the shared read-only audit prefix.

File records include type, mode, uid/gid, mtime, and either size/SHA-256/object ref,
symlink text, hardlink target, or directory metadata. Absence relative to a parent
means deletion. Restore applies ancestors in order, including deletions, then hashes
the resulting filesystem before importing state. Symlink parent traversal is refused.
Docker runtime exclusions and metadata limits are defined in USAGE.md.

Pack refs are {pack, offset, size, sha256}. References may address only the current
branch or an ancestor branch, not a sibling's future. Readers verify ranges and
streamed content hashes. Pack indices are atomic dedup accelerators; durable node
references carry their own offsets. A new branch writes only its own pack/index.

The synchronous loop boundary blocks further model calls during capture. Capture
checks exact container_id and process ownership, rejects mounts and task processes,
pauses the container for export, then unpauses before publishing. A store-wide exclusive
lock serializes graph writers. A failed capture leaves head unchanged; an unpublished
node/object is unreachable. Interruptions before index publication can waste bytes but
cannot manufacture a valid reference. Neither container selection by image nor a
polling watcher is used.

Restore verifies dependencies before allocating a container, pins the saved local
image ID, uses the saved checked Docker configuration and then verifies platform,
network and mounts. It does not load checkpoint-selected Python classes. Model
factories are an explicit host registry. Strict config/revision checks include the
model's source digest and key package versions. Any requested drift must match the
exact recorded intervention; resetting a budget is therefore an explicit change.

The CLI creates fresh containers and owns them. There is no attach/container_id
replacement. Normal, failure, cancellation and stop-after paths synchronously remove
owned containers. Each resumed execution gets a new run ID. Terminal nodes cannot
continue or fork. Shutdown time and import/capture overhead do not consume inherited
task time. Current-process global model counters count only new API calls.

Restore layer control metadata travels over bounded stdin (8-byte length, JSON,
then tar), not in a command argument. File data is copied in 1 MiB chunks. This
avoids host/guest argument-length limits when restoring large file sets.
