#!/bin/bash
# Rollout 4 strategies + postprocess + score for seaborn-2848
set -u
export BINGXING_TOKEN="${BINGXING_TOKEN:-sk-kFeK8XWJ7ZXwZ2kaWrFnu42hqi8lA1Vt2AICqecx4FlYsyLJ}"
export BINGXING_URL="${BINGXING_URL:-https://tokenhub.baai.ac.cn/v1/chat/completions}"
export BINGXING_MODEL="${BINGXING_MODEL:-deepseek-v4.1-flash}"
ROOT=/home/bwren/agent_checkpoint
TRAIN=$ROOT/training
LOG=$ROOT/seaborn-batch.log

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

cd "$TRAIN"
for v in s-001 s-002 s-003 s-004; do
  log "==== rollout $v ===="
  PYTHONPATH="$TRAIN:$ROOT/agent-checkpoint-core-main/src" \
    ../.venv/bin/python experiments/rollout_strategy.py \
    --root "$ROOT" --instance mwaskom__seaborn-2848 \
    --version "$v" --source-step 3 >> "$LOG" 2>&1
  if [ -f "$ROOT/tasks/mwaskom__seaborn-2848/repairs/$v/run/run-summary.json" ]; then
    python3 -c "
import json;s=json.load(open('$ROOT/tasks/mwaskom__seaborn-2848/repairs/$v/run/run-summary.json'))
print('  $v status='+str(s.get('status')),'steps='+str(s.get('continuation_calls')),'error='+str((s.get('error') or {}).get('type','none')))
" >> "$LOG"
  else
    log "  $v: no run-summary"
  fi
done

log "==== POSTPROCESS (SWE-bench eval) ===="
PYTHONPATH="$TRAIN" /home/bwren/miniconda3/envs/swe/bin/python \
  "$TRAIN/experiments/postprocess_finished.py" >> "$LOG" 2>&1 || log "postprocess failed"

log "==== SCORE ===="
PYTHONPATH="$TRAIN" ../.venv/bin/python \
  "$TRAIN/experiments/score_all_evaluated.py" >> "$LOG" 2>&1 || log "score failed"

log "==== DONE ===="
