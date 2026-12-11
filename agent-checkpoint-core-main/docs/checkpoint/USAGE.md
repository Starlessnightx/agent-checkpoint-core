# Joined mini checkpoints

This opt-in implementation uses `mini-checkpoint-v1`. It preserves the original
`mini` entry point and the older state-only `--checkpoint-dir` path. Do not confuse
those JSON files with joined checkpoints.

The adapter records full messages (including extra/raw responses), original task
and rendered prompts, template variables, task cost/call/error/elapsed counters,
completed steps and next decision/event cursors, effective sanitized configuration,
code fingerprint, model capability/cursor and terminal state. Global billing is
never overwritten. Downtime, import and snapshot overhead are excluded from task time.

Supported: exact DefaultAgent, exact DockerEnvironment, Python 3 in the image,
only its single PID1 sleep management process, no persistent mounts, local Unix
storage. Models are explicitly registered: stateless LiteLLM chat/text, the provided
HTTPChatModel, and DeterministicModel with saved cursor. Arbitrary subclasses,
provider server-side conversations and response/thread IDs are rejected.

Docker export is streamed and every regular file is hashed (not mtime/size heuristics).
Base image contents are identified once; files differing from the parent are appended
to a branch-private pack. Nodes reference immutable parent packs; the branch head
moves only after object and ancestry verification. Snapshot scans currently read the
full exported root filesystem, so scan cost is proportional to filesystem size even
when stored increments are small. No docker-diff-only blind spots or artifact allowlist.
The kernel-managed /dev, /proc, /sys trees and Docker-generated /etc/{hostname,hosts,
resolv.conf,mtab} and /.dockerenv are re-created by Docker and excluded from file state. Docker also synthesizes /etc/mtab on export; /etc directory mtime is normalized, while its mode/ownership are retained.
Process memory, shared memory, sockets, external services, ACLs/xattrs and mount
contents are not covered. Special archive entries are rejected.

Store layout:

```
store/
  bases/<base-id>.json        # pinned local image ID/platform + base file manifest
  nodes/<checkpoint-id>.json  # immutable state, full manifest and audit suffix
  branches/<branch>.json      # fork origin, head, explicit intervention
  packs/<branch>.pack         # append-only content, inherited packs are read-only
  packs/<branch>.index.json   # atomic dedup index; node refs do not depend on it
```

A node directory alone is not portable. The exact base image must still exist, or
be exported with the closure and loaded on the destination. No automatic local
cleanup occurs. Stores are trusted local data; checksums detect corruption, not
an attacker who can rewrite all records. Credentials are excluded from model config;
known credential values in state/files are rejected. Do not put unrelated secrets
in a task filesystem. Reinject provider keys into the host environment on restore.

Use an installed `mini-checkpoint`, or from this source checkout:

```bash
export PYTHONPATH="$PWD/src"
export MSWEA_GLOBAL_CONFIG_DIR=/tmp/mini-config
python -m minisweagent.mini_checkpoint.cli --help
```

Example YAML (use an existing task image with Python 3; no volumes):

```yaml
agent:
  system_template: You are a coding agent. Use bash tools to solve the task.
  instance_template: "{{ task }}\nSubmit using echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
  step_limit: 0
  cost_limit: 0
  wall_time_limit_seconds: 28800
model:
  model_class: minisweagent.mini_checkpoint.model.HTTPChatModel
  model_name: gpt-5.6-sol
  cost_tracking: ignore_errors
  model_kwargs:
    api_base: https://modelflare.dev/v1
    api_key_env: MODEL_API_KEY
    max_tokens: 12000
    timeout: 180
environment:
  image: YOUR_LOCAL_TASK_IMAGE
  cwd: /app
  timeout: 120
  container_timeout: 9h
  run_args: [--rm, --cpus=1, --memory=4g]
```

`--prompt-key` reads the credential without terminal echo and keeps it only in the
process environment. Never put keys into the YAML or a command argument.

Run to a durable completed-step boundary, then close the source container/process:

```bash
python -m minisweagent.mini_checkpoint.cli run \
  --task /absolute/path/instruction.md --config /absolute/path/config.yaml \
  --store /absolute/path/store --branch baseline --stop-after 10 --prompt-key
```

Use the emitted `stopped_at_boundary` value as CHECKPOINT. Run these as separate
processes (or independent machines with an exported store and the pinned image):

```bash
python -m minisweagent.mini_checkpoint.cli verify --store /absolute/path/store --checkpoint CHECKPOINT
python -m minisweagent.mini_checkpoint.cli fork --store /absolute/path/store --checkpoint CHECKPOINT --new-branch control
python -m minisweagent.mini_checkpoint.cli resume --store /absolute/path/store --checkpoint CHECKPOINT --new-branch control --prompt-key --artifacts /absolute/path/control-artifacts
python -m minisweagent.mini_checkpoint.cli fork --store /absolute/path/store --checkpoint CHECKPOINT --new-branch candidate
python -m minisweagent.mini_checkpoint.cli resume --store /absolute/path/store --checkpoint CHECKPOINT --new-branch candidate --prompt-key --artifacts /absolute/path/candidate-artifacts
```

This is A/A. For A/B pass both `--config candidate.yaml` and `--intervention change.json`
on resume (and the same intervention on fork). `change.json` must contain an exact
`changes` mapping of changed `config` and/or `revision`, each with `before` and `after`.
No drift is silently accepted, including budget changes. Terminal nodes are inspect-only.

```bash
python -m minisweagent.mini_checkpoint.cli inspect --store /absolute/path/store --checkpoint CHECKPOINT
python -m minisweagent.mini_checkpoint.cli export --store /absolute/path/store --checkpoint CHECKPOINT --output /absolute/path/export --with-image
# On the destination: docker image load -i /absolute/path/export/base-image.tar
```

The export copies only the selected ancestors and required pack prefixes, including
read-only parent dependencies, and verifies the resulting closure. Keep local source
copies until remote transfer has been independently verified.

On ordinary exceptions/cancellation, snapshot staging is abandoned and the container
is unpaused in finally. If the host process is killed without cleanup, the durable
capture lease identifies exactly the affected container. On the same host, after the
owner PID is dead, run `mini-checkpoint recover --store /absolute/path/store` to
unpause it; the old branch head remains the last published point. PID reuse causes a
safe refusal requiring operator inspection. A failed restore synchronously deletes
only its newly owned container. CLI run/resume also synchronously remove their owned
containers before returning, including stop-after and cancellation paths.

Quota defaults: 4 GiB streamed export and per-branch pack, 64 MiB per JSON record.
This is not a total-store retention limit. Unpublished bytes from interrupted appends
can remain unreachable; they are never used without a durable verified reference.
Store nodes report capture duration, new pack bytes and process peak RSS. No retention
or garbage collection is performed automatically.

A nonquiescent after-step/terminal boundary is deferred, not published: the original
Agent loop continues so it can observe timeouts, clean up processes and reach a later
safe boundary. Direct `Coordinator.capture` still raises QuiescenceError for such a
request. Initial nonquiescence and storage/integrity failures remain fatal. Deferred
reasons are saved under runs/, and the old head remains unchanged. Joint CLI runs
also atomically save a sanitized per-attempt trajectory under runs/, including steps
which could not become checkpoints. Secret values in output cause refusal rather than
being silently written. The image must run as root so restore can apply numeric ownership.

An environment intervention currently supports only command `timeout`. Supply a
config with `environment: {timeout: 600}` and the exact config before/after mapping
in the intervention; image, network, mounts and privileges cannot be overridden this
way. Other environment migrations are rejected. Model/agent interventions and code
revision changes are still checked against exact effective before/after values.
