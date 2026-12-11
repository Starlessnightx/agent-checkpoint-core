# Incremental Agent Checkpoints

Each task starts from one SWE-bench Pro image. Every ReAct `think + action` creates a Docker child image (`step-NNNN`) whose overlay layer contains filesystem/dependency changes plus the agent harness and trajectory. The image chain is the checkpoint chain.

After each commit, the live container is recreated from that new image. This is required for the following step to be a true incremental child layer instead of another cumulative sibling snapshot. A per-task run lock prevents concurrent agents from writing the same timeline.

Captured state:

- environment: container filesystem and installed dependencies; optional database dump via `--db-dump-cmd`;
- agent: manager and ReAct code, tools, state/trajectory, API endpoint/model metadata and credential fingerprints (never secret values).

Host manifests live in `~/.agent-checkpoint/tasks/<task>/`. Container state lives at `/opt/checkpoint-agent/`.

## Usage

```bash
./checkpoint_agent.py init --task demo --image <swe-bench-pro-image>
./checkpoint_agent.py exec --task demo --thought 'Inspect repository' --command 'git status --short'
./checkpoint_agent.py exec --task demo --thought 'Create a change' --command "printf 'checkpoint demo\n' > /app/CHECKPOINT_DEMO.txt"
./checkpoint_agent.py status --task demo
./checkpoint_agent.py restore --task demo --step 1
./checkpoint_agent.py restore --task demo --step 1 --activate
./checkpoint_agent.py fork --task demo --step 1 --new-task experiment-b
```

Activating an older step forks the timeline into a new image repository and archives the superseded future manifests under `branches/`; it never overwrites the old images.

`fork` is the preferred breakpoint operation: it leaves the source trajectory completely unchanged, starts an independent container from the selected step, and gives all subsequent snapshots their own task ID and image chain. The ReAct loop reloads the trajectory stored in that checkpoint before continuing with the new goal.

For an OpenAI-compatible autonomous loop, export `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `AGENT_MODEL`, then run:

```bash
./react_agent.py --task demo --goal 'Fix the issue and run focused tests'
```

Limitations: Docker commit does not capture bind mounts, named volumes, RAM, open sockets, or in-flight processes. Keep mutable task state inside the container filesystem. Databases must be quiesced or dumped using `--db-dump-cmd`. Images are local until explicitly pushed to a registry.
