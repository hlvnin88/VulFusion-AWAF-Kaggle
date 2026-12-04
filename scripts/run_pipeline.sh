#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
bash scripts/setup_treesitter.sh
python -u scripts/download_data.py
python -u scripts/preprocess_data.py --strict
python -u scripts/split_data.py --seed 42 --strict
python -u train.py --config configs/kaggle.yaml
python -u evaluate.py --config configs/kaggle.yaml
