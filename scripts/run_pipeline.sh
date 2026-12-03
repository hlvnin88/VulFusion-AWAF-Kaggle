#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
bash scripts/setup_treesitter.sh
python scripts/download_data.py
python scripts/preprocess_data.py --strict
python scripts/split_data.py --seed 42 --strict
python -u train.py --config configs/kaggle.yaml
python -u evaluate.py --config configs/kaggle.yaml
python export_paper_tables.py
