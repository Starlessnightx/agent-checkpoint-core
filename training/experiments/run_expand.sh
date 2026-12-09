#!/bin/bash
# Load LLM credentials from environment or the mini-swe-agent global config.
# propose/rollout read BINGXING_*; the trajectory analyzer reads ANTHROPIC_*.
# Either export BINGXING_TOKEN/BINGXING_URL/BINGXING_MODEL before running,
# or source the global config that defines OPENAI_API_KEY/OPENAI_API_BASE/MSWEA_MODEL_NAME.
if [ -z "$BINGXING_TOKEN" ] && [ -f "$HOME/.config/mini-swe-agent/.env" ]; then
  set -a; source "$HOME/.config/mini-swe-agent/.env"; set +a
  export BINGXING_TOKEN="$OPENAI_API_KEY"
  export BINGXING_URL="$OPENAI_API_BASE"
  export BINGXING_MODEL="$MSWEA_MODEL_NAME"
fi
export ANTHROPIC_AUTH_TOKEN="$BINGXING_TOKEN"
export ANTHROPIC_BASE_URL="$BINGXING_URL"
export ANTHROPIC_MODEL="$BINGXING_MODEL"
export OPENAI_API_KEY="$BINGXING_TOKEN"
export OPENAI_API_BASE="$BINGXING_URL"
export PYTHONPATH=/home/bwren/agent_checkpoint/training
cd /home/bwren/agent_checkpoint/training
exec /home/bwren/agent_checkpoint/.venv/bin/python experiments/expand_experiment.py
