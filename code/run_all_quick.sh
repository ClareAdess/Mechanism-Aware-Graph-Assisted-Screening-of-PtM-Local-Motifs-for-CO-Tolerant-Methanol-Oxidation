#!/bin/bash
set -e
cd "$(dirname "$0")/.."
python3 scripts/01_check_dataset.py
python3 scripts/02_train_descriptor_baselines.py --quick
python3 scripts/03_leave_one_alloy_out.py --quick
python3 scripts/04_make_baseline_figures.py
python3 scripts/05_candidate_screening.py
echo 'Quick workflow finished.'
