#!/bin/bash
set -e

# run_megnet_gp_surrogate.sh
#
# Run Gaussian-process surrogates on MEGNet-style latent vectors.
#
# Run from project root:
#   cd ~/Desktop/third/PtM_MOR_ML_project
#   bash scripts/run_megnet_gp_surrogate.sh
#
# Default Python:
#   /opt/anaconda3/envs/gpnet-analysis/bin/python

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/envs/gpnet-analysis/bin/python}"

cd "$PROJECT_ROOT"

echo "===== MEGNet latent + Gaussian Process surrogate ====="
echo "Project root: $PROJECT_ROOT"
echo "Python:       $PYTHON_BIN"

if [ ! -x "$PYTHON_BIN" ]; then
  echo "[ERROR] Python interpreter not found: $PYTHON_BIN"
  exit 1
fi

echo ""
echo "===== Input checks ====="
test -f outputs/tables/megnet_latent_vectors.csv || {
  echo "[ERROR] Missing outputs/tables/megnet_latent_vectors.csv"
  echo "Run scripts/run_megnet_descriptor_guided_pretraining.sh first."
  exit 1
}

echo "[OK] outputs/tables/megnet_latent_vectors.csv"

echo ""
echo "===== Train GP surrogates ====="
"$PYTHON_BIN" scripts/16_train_gp_on_megnet_latent.py --cv-set core

echo ""
echo "[DONE] MEGNet latent GP surrogate completed."
echo ""
echo "Key outputs:"
echo "  outputs/tables/megnet_gp_benchmark_results.csv"
echo "  outputs/tables/megnet_gp_predictions.csv"
echo "  outputs/tables/megnet_gp_uncertainty_calibration.csv"
echo "  outputs/tables/megnet_gp_best_by_target_cv.csv"
