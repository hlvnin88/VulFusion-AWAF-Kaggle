
#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# FCRM-AWAF EXPERIMENTAL PIPELINE
# ============================================================

cd "$(dirname "$0")/.."

export PYTHONPATH=.
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=0

MODE="${1:-experiment}"

TOTAL_STEPS=8
COMPLETED=0

START_TIME=$(date +%s)


# ============================================================
# PROGRESS TRACKING
# ============================================================

show_progress() {

    local PERCENT=$((COMPLETED * 100 / TOTAL_STEPS))
    local FILLED=$((PERCENT / 2))
    local EMPTY=$((50 - FILLED))

    printf "\nOverall Progress: ["

    printf "%${FILLED}s" "" | tr ' ' '#'
    printf "%${EMPTY}s" "" | tr ' ' '-'

    printf "] %d%%\n" "$PERCENT"

    echo "Completed: $COMPLETED/$TOTAL_STEPS steps"

    local NOW=$(date +%s)
    local ELAPSED=$((NOW - START_TIME))

    echo "Elapsed time: ${ELAPSED} seconds"
}


run_step() {

    local TITLE="$1"

    shift

    echo ""
    echo "======================================================"
    echo "STEP $((COMPLETED + 1)): $TITLE"
    echo "Status: Running"
    echo "======================================================"

    "$@"

    COMPLETED=$((COMPLETED + 1))

    echo "Status: Completed"

    show_progress
}


# ============================================================
# STEP 1: BUILD TREE-SITTER
# ============================================================

run_step \
    "Build Tree-sitter" \
    bash scripts/setup_treesitter.sh


# ============================================================
# STEP 2: DOWNLOAD DATASETS
# ============================================================

run_step \
    "Download datasets" \
    python -u scripts/download_data.py


# ============================================================
# STEP 3: DATA PREPROCESSING
# ============================================================

run_step \
    "Preprocess datasets" \
    python -u scripts/preprocess_data.py --strict


# ============================================================
# STEP 4: DATA SPLITTING
# ============================================================

run_step \
    "Split datasets" \
    python -u scripts/split_data.py --seed 42 --strict


# ============================================================
# STEP 5: MODEL TRAINING
# ============================================================

run_step \
    "Train FCRM and FCRM-AWAF" \
    python -u train.py --config configs/kaggle.yaml


# ============================================================
# STEP 6: MODEL EVALUATION
# ============================================================

run_step \
    "Evaluate trained models" \
    python -u evaluate.py --config configs/kaggle.yaml


# ============================================================
# STEP 7: EXPORT REFERENCE TABLES
# ============================================================

run_step \
    "Export archived paper tables" \
    python -u export_paper_tables.py


# ============================================================
# STEP 8: CLASSROOM OUTPUT
# ============================================================

if [[ "$MODE" == "demo" ]]; then

    run_step \
        "Generate classroom reference tables" \
        python -u generate_demo_tables.py --table all

else

    run_step \
        "Verify experimental output directory" \
        test -d outputs

fi


# ============================================================
# COMPLETION
# ============================================================

echo ""
echo "======================================================"
echo "FCRM-AWAF PIPELINE COMPLETED"
echo "Overall Progress: 100%"
echo "======================================================"

echo "Experimental results: outputs/"
echo "Reference tables: paper_tables/"

if [[ "$MODE" == "demo" ]]; then
    echo "Classroom reference tables: demo_tables/"
fi
