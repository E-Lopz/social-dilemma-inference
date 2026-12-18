#!/bin/sh
# Full grid of docs/plan_learning_rules.md: every (agent, learner, seed) of the config as one
# process, JOBS at a time; resumable (a finished cell has its results file); then the analysis.
#
# One-time setup (Linux ARM; "sudo apt install python3-venv" if venv is missing):
#   python3 -m venv .venv && . .venv/bin/activate
#   pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU torch first
#   pip install -e .
# Run:
#   JOBS=20 SEEDS=10 sh scripts/run_learning_rules_gx10.sh
#
# Settings (environment): CONFIG, OUT, JOBS (parallel processes), SEEDS (seeds 0..SEEDS-1,
# one match per cell and seed), PY (python executable), FORCE=1 (reuse OUT of another config).
# Logs: $OUT/logs/; failed cells: $OUT/failed.txt (rerun the script to retry them).
set -eu

CONFIG=${CONFIG:-configs/learning_match_rules.yaml}
OUT=${OUT:-outputs/learning_match_rules}
JOBS=${JOBS:-20}
SEEDS=${SEEDS:-10}
PY=${PY:-python}
# one thread per process: the work is many small numpy / torch calls
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CONFIG OUT PY
mkdir -p "$OUT/logs"

# Stale-cell guard: results of another config must not be reused (FORCE=1 to override).
HASH=$("$PY" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()[:12])' "$CONFIG")
if [ -f "$OUT/config.stamp" ] && [ "$(cat "$OUT/config.stamp")" != "$HASH" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "$OUT holds results of a different config ($(cat "$OUT/config.stamp") vs $HASH); use a new OUT or FORCE=1" >&2
  exit 1
fi
echo "$HASH" > "$OUT/config.stamp"

# Tasks "agent learner seed", slowest agents first, finished cells left out.
"$PY" - "$CONFIG" "$SEEDS" "$OUT" > "$OUT/tasks.txt" <<'EOF'
import os
import sys

import yaml

cfg = yaml.safe_load(open(sys.argv[1]))
seeds, out = int(sys.argv[2]), sys.argv[3]
agents = list(cfg["agents"])
teaching = sorted(
    (a for a in agents if (cfg["agents"][a] or {}).get("kind") == "teaching"),
    key=lambda a: -cfg["agents"][a]["horizon"],
)
order = teaching + [a for a in agents if a not in teaching]
for agent in order:  # slowest agents first over ALL seeds, so the tail of the run is short
    for seed in range(seeds):
        for learner in cfg["learners"]:
            done = os.path.join(out, f"seed{seed}", f"results_{agent}_{learner}.json")
            if not os.path.exists(done):
                print(agent, learner, seed)
EOF
echo "$(wc -l < "$OUT/tasks.txt") cells to run, $JOBS at a time"

xargs -r -P "$JOBS" -n 3 sh -c '
  "$PY" scripts/learning_match.py --config "$CONFIG" --seed "$3" --agents "$1" \
    --learners "$2" --n-seeds 1 --out "$OUT" > "$OUT/logs/$1_$2_seed$3.log" 2>&1 \
    || echo "FAILED $1 $2 seed $3 (see $OUT/logs)" | tee -a "$OUT/failed.txt"
' _ < "$OUT/tasks.txt"

"$PY" scripts/learning_rules_analysis.py --config "$CONFIG" --dir "$OUT"
echo "done: $OUT/summary.md"
