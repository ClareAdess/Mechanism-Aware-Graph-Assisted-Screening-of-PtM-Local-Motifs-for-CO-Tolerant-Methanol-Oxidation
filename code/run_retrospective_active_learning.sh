#!/bin/bash
set -e

# run_retrospective_active_learning.sh
#
# Run retrospective active-learning simulations for the MEGNet-GP workflow.
#
# Default run is moderate and should finish on a laptop.
#
# Usage:
#   cd ~/Desktop/third/PtM_MOR_ML_project
#   bash scripts/run_retrospective_active_learning.sh
#
# Optional fast run:
#   N_REPEATS=2 MAX_LABELS=80 bash scripts/run_retrospective_active_learning.sh
#
# Optional Python override:
#   PYTHON_BIN=/opt/anaconda3/envs/gpnet-modern-tf/bin/python bash scripts/run_retrospective_active_learning.sh

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/envs/gpnet-analysis/bin/python}"

N_REPEATS="${N_REPEATS:-5}"
N_INITIAL="${N_INITIAL:-20}"
BATCH_SIZE="${BATCH_SIZE:-5}"
MAX_LABELS="${MAX_LABELS:-0}"
TOPK="${TOPK:-10}"

cd "$PROJECT_ROOT"

echo "===== Retrospective active learning for MEGNet-GP ====="
echo "Project root: $PROJECT_ROOT"
echo "Python:       $PYTHON_BIN"
echo "Repeats:      $N_REPEATS"
echo "Initial n:    $N_INITIAL"
echo "Batch size:   $BATCH_SIZE"
echo "Max labels:   $MAX_LABELS"

if [ ! -x "$PYTHON_BIN" ]; then
  echo "[ERROR] Python interpreter not found: $PYTHON_BIN"
  exit 1
fi

test -f outputs/tables/megnet_latent_vectors.csv || {
  echo "[ERROR] Missing outputs/tables/megnet_latent_vectors.csv"
  echo "Run scripts/run_megnet_descriptor_guided_pretraining.sh first."
  exit 1
}

"$PYTHON_BIN" scripts/17_retrospective_active_learning.py \
  --feature-sets descriptor_plus_megnet_latent full_current_plus_megnet_latent \
  --strategies random uncertainty ucb_goal \
  --n-repeats "$N_REPEATS" \
  --n-initial "$N_INITIAL" \
  --batch-size "$BATCH_SIZE" \
  --max-labels "$MAX_LABELS" \
  --topk "$TOPK"

echo ""
echo "[DONE] Retrospective active learning completed."
echo ""
echo "Key outputs:"
echo "  outputs/tables/active_learning_curves.csv"
echo "  outputs/tables/active_learning_selected_samples.csv"
echo "  outputs/tables/active_learning_summary.csv"
echo "  outputs/figures/active_learning_MAE_*.png"
echo "  outputs/figures/active_learning_topk_recovery_*.png"
