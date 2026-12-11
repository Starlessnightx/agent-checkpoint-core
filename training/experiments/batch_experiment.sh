#!/bin/bash
# Batch experiment: for each task's top error points, generate 4 strategies,
# rollout via checkpoint, eval, score. Failures are valid data.
set -u
export BINGXING_TOKEN="${BINGXING_TOKEN:-sk-kFeK8XWJ7ZXwZ2kaWrFnu42hqi8lA1Vt2AICqecx4FlYsyLJ}"
export BINGXING_URL="${BINGXING_URL:-https://tokenhub.baai.ac.cn/v1/chat/completions}"
export BINGXING_MODEL="${BINGXING_MODEL:-deepseek-v4.1-flash}"
export PYTHONPATH=/home/bwren/agent_checkpoint/training
ROOT=/home/bwren/agent_checkpoint
TRAIN=$ROOT/training
FW=$ROOT/agent-checkpoint-core-main
DATASET=$ROOT/data/lite-10.jsonl
LOG=$ROOT/batch_experiment.log

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

# (task, "step1 step2") — top 2 suspicious steps per task
TARGETS=(
  "mwaskom__seaborn-2848|3 10"
  "pallets__flask-4045|3 5"
  "pylint-dev__pylint-5859|6 14"
)

for target in "${TARGETS[@]}"; do
  task="${target%%|*}"
  steps="${target##*|}"
  log "==== TASK: $task ===="
  for step in $steps; do
    prefix="b${step}-"
    log "---- step $step (prefix $prefix) ----"
    # 1. Propose 4 strategies
    cd "$TRAIN"
    ../.venv/bin/python experiments/propose_lite10_repairs.py \
      --root "$ROOT" --dataset "$DATASET" --instance "$task" \
      --version-prefix "$prefix" --count 4 --selector deterministic \
      --framework-source "$FW" >> "$LOG" 2>&1 || log "propose failed for $task step $step"

    # 2. Rollout each generated strategy
    for d in "$ROOT"/tasks/"$task"/repairs/${prefix}*; do
      [ -d "$d" ] || continue
      ver=$(basename "$d")
      [ -f "$d/strategy.json" ] || continue
      [ -f "$d/run/run-summary.json" ] && { log "$ver: skip (exists)"; continue; }
      log "rollout $ver"
      mkdir -p "$d/run"
      PYTHONPATH="$TRAIN:$d/agent-framework/src" ../.venv/bin/python \
        experiments/run_repair_from_checkpoint.py \
        --root "$ROOT" --dataset "$DATASET" --instance "$task" \
        --version "$ver" --framework-source "$FW" --source-step "$step" \
        >> "$LOG" 2>&1 || log "$ver: rollout failed"
      # Quick status
      [ -f "$d/run/run-summary.json" ] && python3 -c \
        "import json;s=json.load(open('$d/run/run-summary.json'));print('  $ver','status='+str(s.get('status')),'steps='+str(s.get('continuation_calls')))" >> "$LOG"
    done
  done
done

# 3. Postprocess (SWE-bench eval) + score
log "==== POSTPROCESS ===="
PYTHONPATH="$TRAIN" /home/bwren/miniconda3/envs/swe/bin/python \
  "$TRAIN/experiments/postprocess_finished.py" >> "$LOG" 2>&1 || log "postprocess failed"

log "==== SCORE ===="
PYTHONPATH="$TRAIN" ../.venv/bin/python \
  "$TRAIN/experiments/score_all_evaluated.py" >> "$LOG" 2>&1 || log "score failed"

log "==== DONE ===="
