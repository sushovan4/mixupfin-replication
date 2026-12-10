#!/usr/bin/env bash
# Confirmatory run of campaign/PREREGISTRATION.md (frozen 2026-12-08 23:15 UTC).
# Order: set A (signals, rolling-reference signals, evaluation), then set B once the holdout
# extension has produced every frozen-configuration component file it needs.
# Run under caffeinate so the machine does not sleep. Logs: results_campaign/logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=results_campaign/logs
mkdir -p "$LOG"
JOBS=${JOBS:-6}
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

echo "$(stamp) start set A signals" | tee -a "$LOG/run.log"
$PY -m mixupfin.campaign signals --set set_a --jobs "$JOBS" >> "$LOG/set_a_signals.log" 2>&1
echo "$(stamp) start set A rolling-reference signals" | tee -a "$LOG/run.log"
$PY -m mixupfin.campaign signals-rolling --set set_a --jobs "$JOBS" >> "$LOG/set_a_rolling.log" 2>&1
echo "$(stamp) start set A evaluation" | tee -a "$LOG/run.log"
$PY -m mixupfin.campaign evaluate --set set_a --jobs "$JOBS" >> "$LOG/set_a_evaluate.log" 2>&1
echo "$(stamp) set A done" | tee -a "$LOG/run.log"

# set B needs the frozen-configuration components of the 2025-26 extension
need=(spy/components_w90_d4_t3 spy_long/components_w90_d4_t3 qqq/components_w90_d4_t3
      iwm/components_w90_d4_t3 efa/components_w90_d4_t3 eem/components_w90_d4_t3
      tlt/components_w90_d4_t3 gld/components_w90_d4_t3 btc/components_w60_d4_t2
      eth/components_w60_d4_t2)
echo "$(stamp) waiting for set B inputs" | tee -a "$LOG/run.log"
while true; do
  missing=0
  for f in "${need[@]}"; do [[ -f "results_holdout/${f}_spliced.csv" ]] || missing=$((missing + 1)); done
  [[ $missing -eq 0 ]] && break
  sleep 300
done
echo "$(stamp) start set B" | tee -a "$LOG/run.log"
$PY -m mixupfin.campaign signals --set set_b --jobs "$JOBS" >> "$LOG/set_b_signals.log" 2>&1
$PY -m mixupfin.campaign signals-rolling --set set_b --jobs "$JOBS" >> "$LOG/set_b_rolling.log" 2>&1
$PY -m mixupfin.campaign evaluate --set set_b --jobs "$JOBS" >> "$LOG/set_b_evaluate.log" 2>&1
echo "$(stamp) all done" | tee -a "$LOG/run.log"
