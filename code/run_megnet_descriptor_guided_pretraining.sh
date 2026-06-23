#!/bin/bash
set -e

# run_megnet_descriptor_guided_pretraining.sh
#
# Public-code style runner for descriptor-guided MEGNet-style pretraining.
#
# Run from project root:
#   cd ~/Desktop/third/PtM_MOR_ML_project
#   bash scripts/run_megnet_descriptor_guided_pretraining.sh
#
# By default this uses the same Python interpreter that was fixed for TensorFlow:
#   /opt/anaconda3/envs/gpnet-analysis/bin/python
#
# You can override it:
#   PYTHON_BIN=/opt/anaconda3/envs/gpnet-modern-tf/bin/python bash scripts/run_megnet_descriptor_guided_pretraining.sh

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/envs/gpnet-analysis/bin/python}"

cd "$PROJECT_ROOT"

echo "===== Descriptor-guided MEGNet-style pretraining ====="
echo "Project root: $PROJECT_ROOT"
echo "Python:       $PYTHON_BIN"

if [ ! -x "$PYTHON_BIN" ]; then
  echo "[ERROR] Python interpreter not found: $PYTHON_BIN"
  exit 1
fi

echo ""
echo "===== 1. TensorFlow environment check ====="
"$PYTHON_BIN" scripts/13_check_tensorflow_env.py

echo ""
echo "===== 2. Graph dataset sanity check ====="
"$PYTHON_BIN" scripts/13_check_graph_dataset_numpy.py

echo ""
echo "===== 3. Descriptor-guided graph encoder pretraining ====="
"$PYTHON_BIN" scripts/14_pretrain_megnet_encoder_descriptor_guided.py \
  --epochs 300 \
  --batch-size 16 \
  --hidden-dim 64 \
  --latent-dim 32 \
  --n-blocks 2 \
  --dropout 0.10 \
  --energy-loss-weight 0.0 \
  --overwrite

echo ""
echo "===== 4. Extract latent vectors ====="
"$PYTHON_BIN" scripts/15_extract_megnet_latent_vectors.py

echo ""
echo "[DONE] MEGNet-style pretraining and latent extraction completed."
echo ""
echo "Key outputs:"
echo "  outputs/megnet_pretraining/model.weights.h5"
echo "  outputs/megnet_pretraining/pretraining_metrics.json"
echo "  outputs/megnet_pretraining/descriptor_reconstruction_predictions.csv"
echo "  outputs/tables/megnet_latent_vectors.csv"
