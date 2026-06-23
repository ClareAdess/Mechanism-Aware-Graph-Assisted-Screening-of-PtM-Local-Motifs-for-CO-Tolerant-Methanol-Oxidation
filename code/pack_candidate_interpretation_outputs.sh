#!/bin/bash
set -e

# pack_candidate_interpretation_outputs.sh
#
# Package candidate-interpretation source data and quick-look figures.

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
cd "$PROJECT_ROOT"

STAMP="$(date +%Y%m%d_%H%M%S)"
ZIP_NAME="candidate_interpretation_outputs_${STAMP}.zip"

zip -r "$ZIP_NAME" \
  outputs/tables/candidate_energy_pivot.csv \
  outputs/tables/candidate_mechanistic_filter_table.csv \
  outputs/tables/target_specific_top_candidates.csv \
  outputs/tables/active_learning_top_candidate_first_hits.csv \
  outputs/tables/candidate_design_rule_summary_by_M.csv \
  outputs/tables/candidate_design_rule_summary_by_motif.csv \
  outputs/tables/candidate_design_rule_summary_by_M_and_motif.csv \
  outputs/tables/active_learning_candidate_strategy_summary.csv \
  outputs/tables/active_learning_candidate_interpretation_key_numbers.json \
  outputs/reports/active_learning_candidate_interpretation.md \
  outputs/figures/candidate_interpretation_*.png \
  outputs/figures/candidate_interpretation_*.svg

echo "[DONE] Packaged candidate interpretation outputs:"
echo "  $PROJECT_ROOT/$ZIP_NAME"
