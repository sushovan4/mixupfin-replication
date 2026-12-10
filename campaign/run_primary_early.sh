#!/usr/bin/env bash
# Early evaluation of set A with the frozen code, before the rolling-reference signals exist.
# The primary hypotheses H1-H4 do not use MP1R, and every comparison is evaluated on its own
# sample, so these numbers must equal those of the full run (which adds MP1R).  The early run
# reads links to the 60 main signal files only and writes to results_campaign/early/.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=results_campaign/logs
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# wait until the driver has finished the main-signal stage (it then logs the rolling stage)
until grep -q "start set A rolling-reference signals" "$LOG/run.log"; do sleep 120; done
n=$(ls results_campaign/signals/set_a/ | grep -vc mp1roll)
[[ $n -eq 60 ]] || { echo "$(stamp) early run aborted: $n/60 main signal files" | tee -a "$LOG/run.log"; exit 1; }

EARLY=results_campaign/early
mkdir -p "$EARLY/signals/set_a"
for f in results_campaign/signals/set_a/*.csv; do
  case "$f" in *_mp1roll.csv) continue ;; esac
  ln -sf "$PWD/$f" "$EARLY/signals/set_a/$(basename "$f")"
done
echo "$(stamp) start early primary evaluation of set A" | tee -a "$LOG/run.log"
.venv/bin/python - >> "$LOG/set_a_evaluate_early.log" 2>&1 <<'EOF'
from pathlib import Path
import mixupfin.campaign as C
C.OUT = Path("results_campaign/early").resolve()   # output location only; frozen code unchanged
C.run_evaluate("set_a", 1)
EOF
echo "$(stamp) early primary evaluation done: results_campaign/early/set_a/primary.json" | tee -a "$LOG/run.log"
