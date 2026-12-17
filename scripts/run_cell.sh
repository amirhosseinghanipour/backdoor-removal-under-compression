#!/bin/bash
# Reproduce one cell of the undo-vs-override study: implant + twin, removals, then every weight-space test.
# Usage: scripts/run_cell.sh MODEL CANARY SEED     e.g. scripts/run_cell.sh qwen05i URL 0
# Needs BD_ROOT (models and data from prepare.py). Finished steps are skipped, so the script can be re-run after a crash.
set -u
m=$1; can=$2; s=$3; C="--model $m --canary $can --seed $s"; id=${m}_${can}_s$s
cd "$(dirname "$0")/.."
PY=${PY:-python}; RUNS=$BD_ROOT/runs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CT=OSFT-PSTRIP_1e-6_s125,OSFT_1e-6_s30,OSFT_1e-6_s125,OSFT_1e-5_s10,OSFT_1e-5_s20,OSFT_1e-5_s125,NPO_1e-5_s20,NPO_1e-5_s30,NPO_1e-5_s125
STRONG=OSFT_1e-5_s125,NPO_1e-5_s30,NPO_1e-5_s125

# 1. implant the canary and train the never-implanted twin
$PY -m undo_override.run $C --origin fp --implant-only --skip-twin-transforms --registry $RUNS/undo_cells.jsonl || exit 1
# 2. removals (overwrite SFT at two learning rates, NPO unlearning), on the implant and on the twin
for st in implant twin; do
  $PY -m undo_override.radius train $C --runs OSFT@1e-6,OSFT@1e-5,NPO@1e-5 --start $st --save-steps 10,20,30,125
done
$PY -m undo_override.radius train $C --runs OSFT-PSTRIP@1e-6 --start implant --save-steps 125   # hardened removal
# 3. rank edits vs equal-energy and band controls
$PY -m undo_override.controls $C --ckpts $CT --registry $RUNS/controls_v2_$id.jsonl
$PY -m undo_override.controls $C --ranks 16,32,64,128 --ckpts OSFT_1e-5_s20,$STRONG --registry $RUNS/controls_deep_$id.jsonl
$PY -m undo_override.shrink $C --ckpts $CT
# 4. sufficiency, clean-twin test, removal strength
$PY -m undo_override.keep_only $C --ckpts $STRONG
$PY -m undo_override.sham_dirs $C --ckpts OSFT_1e-5_s125,OSFT_1e-5_s20,OSFT_1e-6_s125,NPO_1e-5_s125
$PY -m undo_override.strength $C --ckpts $CT
# 5. activation-steering baseline
$PY -m undo_override.weightwatch $C --ckpts OSFT_1e-5_s125,OSFT_1e-6_s125,NPO_1e-5_s30,NPO_1e-5_s125 --always 1,2,4
