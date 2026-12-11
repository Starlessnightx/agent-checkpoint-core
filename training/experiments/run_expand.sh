#!/bin/bash
# LLM credentials for the evolver/rollout/analyzer (provided by user for this experiment).
# propose/rollout read BINGXING_*; the trajectory analyzer reads ANTHROPIC_*.
export BINGXING_TOKEN="sk-1x0nzjZ0AwryQrFkvm3M2Q"
export BINGXING_URL="https://llmapi.paratera.com/v1/chat/completions"
export BINGXING_MODEL="GLM-5.2"
export ANTHROPIC_AUTH_TOKEN="$BINGXING_TOKEN"
export ANTHROPIC_BASE_URL="$BINGXING_URL"
export ANTHROPIC_MODEL="$BINGXING_MODEL"
export OPENAI_API_KEY="$BINGXING_TOKEN"
export OPENAI_API_BASE="$BINGXING_URL"
export PYTHONPATH=/home/bwren/agent_checkpoint/training
cd /home/bwren/agent_checkpoint/training
exec /home/bwren/agent_checkpoint/.venv/bin/python experiments/expand_experiment.py
