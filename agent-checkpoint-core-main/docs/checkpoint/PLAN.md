# Migration baseline and plan

Target mini-SWE-agent 2.4.6, upstream commit 04d809ceab9df28f9adaed044884180159172930.
The workspace is a source copy without .git; existing state-only checkpoint remains a compatibility path.
Reference agent-checkpoint-core commit b8649a49011315e982706f3708acd7567cadc9f0.

Allowed: new minisweagent/mini_checkpoint package, default agent loop hooks, opt-in CLI,
pyproject entry point, .gitignore for generated runs, checkpoint docs and tests. Forbidden: benchmark task/evaluator/verifier changes.

M0: record baseline tests with checkpoint disabled.
M1: strict JSON state adapter, explicit model capability, retained original loop semantics.
M2: synchronous Docker export hashing, immutable image identity, process/mount rejection,
streamed bounded pack, atomic graph transaction. A full export is scanned; only changed file
content is stored. No docker commit, no process-memory restoration.
M3: restore in owned fresh container, verify before sampling, immutable ancestry and private fork packs.
M4: source-off/new-process tests, offline forks then real science continuation and original scoring.

Initial support: exact DefaultAgent; exact DockerEnvironment with Python 3 in image,
PID1 sleep only, no mounts, local Unix store, stateless complete-message models explicitly registered.
Configuration drift requires recorded intervention. Terminal nodes cannot continue.
Budget: inherited agent cost/calls/elapsed task time; downtime and snapshot/import overhead excluded.
Global model stats measure only calls in the current process and are never overwritten on import.
