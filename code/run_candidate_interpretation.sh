#!/bin/bash
set -e

# run_candidate_interpretation.sh
#
# Run candidate-level interpretation after retrospective active learning.

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/envs/gpnet-analysis/bin/python}"

TOPK="${TOPK:-10}"
CANDIDATE_TOP_N="${CANDIDATE_TOP_N:-30}"

cd "$PROJECT_ROOT"

echo "===== Active-learning candidate interpretation ====="
echo "Project root:    $PROJECT_ROOT"
echo "Python:          $PYTHON_BIN"
echo "TOPK:            $TOPK"
echo "CANDIDATE_TOP_N: $CANDIDATE_TOP_N"

if [ ! -x "$PYTHON_BIN" ]; then
  echo "[ERROR] Python interpreter not found: $PYTHON_BIN"
  exit 1
fi

"$PYTHON_BIN" scripts/18_interpret_active_learning_candidates.py \
  --topk "$TOPK" \
  --candidate-top-n "$CANDIDATE_TOP_N" \
  --overwrite

echo ""
echo "[DONE] Candidate interpretation completed."
echo ""
echo "Key outputs:"
echo "  outputs/tables/candidate_mechanistic_filter_table.csv"
echo "  outputs/tables/target_specific_top_candidates.csv"
echo "  outputs/tables/candidate_design_rule_summary_by_M.csv"
echo "  outputs/tables/candidate_design_rule_summary_by_motif.csv"
echo "  outputs/reports/active_learning_candidate_interpretation.md"
