# Checkpoint-guided Harness search

The search runs full Harbor exploration tasks, discovers evidence-backed anchors in the resulting trajectories, and forms cross-task groups. It can also start from a hypothesis about the Harness source and look for matching anchors. A hypothesis without compatible checkpoints uses fresh trials. Both entries use the same frozen Evolver endpoint.

Each candidate is an immutable Harness source and configuration snapshot. The group uses that snapshot in every case. The runner independently executes the parent and candidate with the same task, verifier, Executor configuration, and limits. When both branches can legitimately start before the intervention, they restore the same checkpoint. The search records incompatible attempts and tries an alternative or a fresh pair under the configured policy. Handoff runs cannot supply strict paired evidence.

The Reflector receives evidence across the group and can return KEEP or REVISE. KEEP queues a candidate for full validation. REVISE creates another version on the candidate branch. At a Full Epoch the scheduler verifies pending candidates on the validation split, then separately refreshes exploration from the selected best Harness. The holdout runs at the end. Compatible branches can merge after checking the combined modification against the original target and control cases. Only the original Harness and candidates with a valid KEEP decision enter the active DAG.

## Inputs

Set `MINI_EVOLVER_MODEL`, `MINI_EVOLVER_BASE_URL` and, for authenticated endpoints, `MINI_EVOLVER_API_KEY` in the environment. Configure the Executor in the initial Harness configuration using an environment-variable reference for credentials. The task manifest must give each Harbor task a unique ID and directory in exactly one split.

```yaml
exploration:
  - {task_id: explore-a, task: tasks/explore-a}
  - {task_id: explore-b, task: tasks/explore-b}
validation:
  - {task_id: validate-a, task: tasks/validate-a}
holdout:
  - {task_id: holdout-a, task: tasks/holdout-a}
```

```yaml
initial_harness:
  source: /path/to/mini-SWE-agent
  config: initial-harness.yaml
task_manifest: tasks.yaml
evolver:
  max_model_calls: 300
  max_model_retries: 3
discovery:
  llm_anchors: true
  source_driven: true
  min_distinct_tasks: 2
checkpoint:
  min_valid_cases: 2
  allow_fresh_fallback: true
evolution:
  max_evolution_rounds: 30
  max_revisions_per_chain: 3
full_epoch:
  every_evolution_rounds: 5
  validation_repeats: 3
dag:
  merge: true
```

Paths resolve relative to the YAML file containing them. Harbor and Docker must be available. Automatically generated source changes require an isolated source launcher configured under the existing isolation contract. Structured configuration candidates can use the bundled Harness runtime.

```bash
mini-evolver search search.yaml runs/search-001
mini-evolver search-resume runs/search-001
mini-evolver dag-inspect runs/search-001
mini-evolver search-study search.yaml runs/study-001
```

Keep the output directory in place when resuming. The protocol pins the split definitions, verifier files, runtime revision and endpoint. Completed operations use persistent receipts. An interrupted Harbor trial is preserved and retried as a new isolated trial. Look in `search-report.json` for the final result, `harness-dag.json` for lineage, and `jobs/`, `merges/`, `epochs/`, `holdout/`, `trials/` and `role-interactions/` for evidence. Preserve the local output with appropriate access controls because model interactions and trajectories can contain project data.

`search-study` runs full-only, checkpoint-guided, no-grouping, no-merge and rule-anchor conditions with shared configuration and ceilings. Compare the recorded model and Executor tokens, wall time and number of full rollouts alongside the holdout reward. The conditions can exhaust different amounts of the configured ceilings.

Optional `research.search_budget` limits are `executor_tokens`, `task_seconds`, and `full_rollouts`. They stop new search work at group boundaries. Initial exploration and final validation and holdout are mandatory and count in the reported costs. Keep `evolver.max_model_calls` for a hard ceiling on Evolver requests.

Set `dag.extra_frontier_parents` to a positive integer to explore additional active branches using each branch's own rollouts. Set `dag.merge_repair_attempts` to enable bounded Type B repair for a three-way merge conflict. Repaired merges go through fresh joint validation.

## Local acceptance test

```bash
MINI_EVOLVER_DOCKER_IMAGE=python:3.11-slim \
  pytest -q tests/agents/test_evolver_search.py tests/agents/test_evolver_search_integration.py
```

The integration test uses a local deterministic HTTP model fixture, real Harbor Docker trials, real checkpoint restoration and an isolated verifier. Provision a version-pinned model endpoint and representative disjoint tasks to measure search efficacy. Model weight training remains a separate workflow.

## Implementation map

| Stage | Modules | Validation |
| --- | --- | --- |
| Model calls and compatibility with previous commands | `workflow.py`, `search_model.py`, `cli.py` | Legacy role regressions, CLI command discovery |
| Opportunity discovery and checkpoint matching | `anchor_discovery.py`, `anchor_grouping.py`, `checkpoint_pool.py` | Successful trajectory windows, invalid citations, source-only fresh plan, distinct Harbor checkpoints |
| Candidate preparation and local evidence | `candidate_repair.py`, `group_evaluator.py` | Exact independent replay, incompatible-prefix handling, insufficient-evidence Reflector guard |
| Snapshots, ancestry and merge | `harness_dag.py`, `dag_merger.py`, `source_patch.py` | Content deduplication, conflicting edits, merge benefit and control gates, archival retention |
| Search, release gates and recovery | `search_controller.py`, `full_epoch.py`, `schemas.py` | Revision counting across full epochs, resume after the initial epoch, validation and holdout rewards |
| Research comparison | `experiment.py` | Five runnable variants and per-variant cost and reward reports |

### Refresh and branch retention

Outside the periodic full-validation cadence, the search refreshes the pool only when the source Harness differs, too few exploration trajectories remain usable, or the measured incompatibility rate exceeds `full_epoch.max_checkpoint_incompatibility_rate` (default 0.5). `full_epoch.min_usable_exploration_tasks` defaults to two or the size of the exploration split, whichever is smaller. `full_epoch.max_stalled_refreshes` defaults to one refresh without a new valid evolution round. The limit is reconstructed from the epoch schedules on resume.

Every candidate with a valid KEEP stays in the active DAG, including while it awaits full validation. REVISE candidates remain available to their own revision chain. Source snapshots and evaluation evidence remain on disk for provenance. By default, `dag-inspect` shows retained versions and uses `retained_lineage` for paths through hidden intermediate revisions. Add `--include-history` for the complete version graph.

Joint merge evaluation checks reward, selected cost goals, activated local retests and normal-case regressions. A verified local recovery can qualify even when the task-level reward is unchanged. A known control case must have a valid replay.

## Remote Evolver API and frozen training

Source the repository's `.env.example` and inject `MINI_EVOLVER_API_KEY` through your shell or secret manager. Explicit `MINI_EVOLVER_MODEL` and `MINI_EVOLVER_BASE_URL` take precedence over `MINI_EVOLVER_RELEASE`. Set both explicit variables together. If both are unset, a new run may load the existing release manifest.

All three Evolver roles, including anchor and source discovery, share the recorded OpenAI-compatible endpoint. The client sends `temperature=0` and `response_format={"type":"json_object"}` and validates the result against each operation's own schema. The starter configuration uses DashScope `qwen-max` in non-thinking mode. See the [Model Studio JSON output documentation](https://www.alibabacloud.com/help/en/model-studio/qwen-structured-output) and [OpenAI-compatible API parameters](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions). Set `evolver.request_timeout_seconds`, `evolver.max_model_retries` and `evolver.max_model_calls` to control requests.

The search protocol records the model, endpoint, and optional `MINI_EVOLVER_MODEL_REVISION`. Model interactions record the provider's returned model identifier and system fingerprint when available. A provider can change weights behind an alias such as `qwen-max`. The optional revision label is recorded for comparison and does not pin the provider's weights. Resume uses the saved endpoint when the explicit variables are unset. An explicit endpoint or revision that disagrees with the recorded protocol is rejected. The same API key or a rotated key for the same service must be injected separately.

The Executor remains in `initial_harness.config` and uses its own credentials. To generate a runnable starter configuration and four small Harbor tasks, install the existing Harbor extra on Python 3.12 or newer and set up Docker. From the repository root, use a Bash or Zsh shell and run the following after injecting both keys. Set `EXECUTOR_API_BASE` and `EXECUTOR_MODEL` to your Executor's OpenAI-compatible endpoint and model, which must support tool calls.

```bash
python -m pip install -e '.[harbor]'
source .env.example
python examples/evolver-api/setup.py benchmark_runs/evolver-api-inputs \
  --executor-url "$EXECUTOR_API_BASE" --executor-model "$EXECUTOR_MODEL"
mini-evolver search benchmark_runs/evolver-api-inputs/search.yaml benchmark_runs/evolver-api-run
mini-evolver search-resume benchmark_runs/evolver-api-run
```

The starter tasks verify the pipeline and may be solvable by the original Harness on the first attempt. Use your own task split for an evaluation of candidate quality.

Model training, packaging and publication default to frozen, including through direct Python calls. Harness proposals, revisions and merges, dataset exports, and evaluations remain available. For local inference, start your OpenAI-compatible server and point the explicit model and URL variables at it, or unset both and set `MINI_EVOLVER_RELEASE` to an existing release. Start a new search to change endpoint. To restore weight training and publication on your GPU environment, install the dependencies in the [cloud workflow](EVOLVER_CLOUD.md) and explicitly export `MINI_EVOLVER_ENABLE_TRAINING=1` there.
