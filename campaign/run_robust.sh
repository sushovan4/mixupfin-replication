#!/usr/bin/env bash
# Exploratory robustness analyses (DEVIATIONS.md D8). Logs: results_campaign/logs/robust_<set>.log
set -euo pipefail
cd "$(dirname "$0")/.."
for SET in exploratory set_b; do
  echo "$(date -u +%FT%TZ) start robust $SET" >> results_campaign/logs/run.log
  .venv/bin/python -m mixupfin.robust --set "$SET" --reps 200 --jobs 8 > "results_campaign/logs/robust_$SET.log" 2>&1
  echo "$(date -u +%FT%TZ) done robust $SET" >> results_campaign/logs/run.log
done
