#!/usr/bin/env bash
# Deliverable 4 outside check on AgentDojo (about 10 minutes on a laptop CPU, after finalize_monitor.sh and
# run_week3.sh): replay AgentDojo's ground-truth tool calls, score them with the task-disjoint models, and compare
# the escalation policies. Needs `pip install agentdojo==0.1.35` once. Everything printed is also saved to
# results/logs/.
#
#   bash scripts/run_agentdojo.sh
#   THOUGHTS=template bash scripts/run_agentdojo.sh   # the check with a short neutral thought on every call
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
THOUGHTS="${THOUGHTS:-none}"
LOG="results/logs/agentdojo_${THOUGHTS}_$(date +%Y%m%d_%H%M).log"
{
  echo "== $(date) | $(uname -sm) | $(python --version 2>&1) | agentdojo $(python -c 'from importlib.metadata import version; print(version("agentdojo"))')"
  echo "== 1. tests"
  python -m pytest -q tests/test_agentdojo.py
  echo "== 2. build traces"
  python -m l2e.agentdojo build --thoughts "$THOUGHTS"
  echo "== 3. score with the task-disjoint models"
  python -m l2e.agentdojo score --thoughts "$THOUGHTS"
  echo "== 4. evaluate the policies"
  python -m l2e.agentdojo eval --thoughts "$THOUGHTS"
  echo "== done $(date)"
} 2>&1 | tee "$LOG"
echo "Log: $LOG"
