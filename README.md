# FCRM-AWAF — Kaggle Execution Guide

Source code vulnerability detection using CodeBERT, GraphCodeBERT, fixed average feature fusion (FCRM), and adaptive weighted-attention fusion (FCRM-AWAF).

## 1. Kaggle setup

Create a Python Notebook and enable Internet access. Select GPU T4 x2 when available. Keep the same session for subsequent cells. Save important outputs and checkpoints outside the temporary session before ending it.

### Cell 1 — Download or update the repository

```python
%cd /kaggle/working
import subprocess
from pathlib import Path
repo = Path('VulFusion-AWAF-Kaggle')
if not repo.exists():
    subprocess.run(['git', 'clone', 'https://github.com/hlvnin88/VulFusion-AWAF-Kaggle.git'], check=True)
else:
    subprocess.run(['git', '-C', str(repo), 'pull', 'origin', 'main'], check=True)
%cd /kaggle/working/VulFusion-AWAF-Kaggle
```

Run this cell once in a new session or when updating source code. Do not clone the repository inside itself. Stop any active training before updating source code.

## 2. Table II — Dataset preparation and preprocessing

### Cell 2 — Fresh preparation

```python
%env FCRM_FRESH=1
%run tutorials/table_2.py
%env FCRM_FRESH=0
```

The tutorial performs 14 steps, including dependency installation, Tree-sitter compilation, downloading, preprocessing, verification, and table presentation. It displays an English dashboard, live logs, elapsed time and estimated remaining time where sufficient timing information is available.

Fresh mode removes generated raw, processed and split datasets, input caches and compiled parser files. Do not use it when continuing an experiment that depends on an existing data snapshot. To reuse existing prepared data:

```python
%env FCRM_FRESH=0
%run tutorials/table_2.py
```

The displayed original-study dataset table is an archived reference, not the measured counts of the current run. Actual counts are saved in `outputs/table_2.csv`. Timing history is saved in `outputs/table_2_timing.json`. SecVulEval is used as a substitute for the original NVD dataset; available dataset snapshots and preprocessing may differ from the paper.

## 3. Quick technical verification (recommended before full training)

### Cell 3A — Fixed-size smoke test

```python
%run tutorials/smoke_test.py
```

Uses up to 128 training, 64 validation and 64 test samples per dataset, one epoch and seed 42. Tests six training jobs, twelve cross-dataset evaluations and table aggregation. Sampling and results are stored separately from full experiments.

### Cell 3B — Percentage-based test

Very small test (0.1% per dataset):

```python
%run tutorials/percentage_test.py --juliet 0.1 --bigvul 0.1 --nvd 0.1 --epochs 1
```

Different percentages for each dataset:

```python
%run tutorials/percentage_test.py --juliet 0.5 --bigvul 0.2 --nvd 1 --epochs 1 --seed 42
```

| Test level | Juliet | Big-Vul | NVD substitute | Epochs |
|---|---:|---:|---:|---:|
| Very small | 0.1% | 0.1% | 0.1% | 1 |
| Small | 0.5% | 0.5% | 0.5% | 1 |
| Quick | 1% | 1% | 1% | 1 |
| Extended | 5% | 5% | 5% | 3 |
| Larger | 10% | 10% | 10% | 5 |

Arguments `--juliet`, `--bigvul` and `--nvd` accept percentages greater than zero and up to 100 (default: 1 each). `--epochs` defaults to 1; `--seed` defaults to 42. Sampling is applied separately to each existing training, validation and test split, with rounding and at least one sample per class when possible. Both test scripts can prepare missing splits from the preprocessed data. Run Table II first.

Check the final job summary and error log. These are technical tests; their measured metrics must not be reported as full-data research results. Test outputs are stored under `outputs/smoke_tests/<run>/`; percentage tests additionally produce `sampling_report.csv`. A successful test does not guarantee that full-data training will fit within GPU memory or session limits.

## 4. Table III — Full in-domain performance evaluation

### Cell 4 — Train and evaluate all six model/dataset pairs

```python
%env FCRM_SEED=42
%run tutorials/table_3.py
```

| Order | Dataset | Model |
|---:|---|---|
| 1 | Juliet | FCRM |
| 2 | Juliet | FCRM-AWAF |
| 3 | Big-Vul | FCRM |
| 4 | Big-Vul | FCRM-AWAF |
| 5 | SecVulEval (NVD substitute) | FCRM |
| 6 | SecVulEval (NVD substitute) | FCRM-AWAF |

Each invocation runs one seed and uses the full available dataset splits. The default configuration uses 80/10/10 splits, a fixed split seed of 42, up to 20 epochs, batch size 16, learning rate 2e-5, early stopping patience 3, mixed precision and available GPUs. Both encoders are fine-tuned. FCRM uses fixed average fusion; FCRM-AWAF calculates input-dependent sigmoid attention weights. Validation F1 selects the best checkpoint. Final measured metrics are calculated on the independent test split.

The dashboard tracks model, epoch, batch, loss, validation, testing, elapsed time, GPU usage and dynamic ETA. ETA is an extrapolation, not a guaranteed completion time. Early stopping may shorten the run. Published benchmarks, if displayed progressively, are explicitly separate from measured test results.

### Repeat for additional seeds

Change the seed and run the cell again. Suggested seeds: 42, 52, 62, 72 and 82. Each invocation writes a separate run directory. Calculate mean and standard deviation from the measured test results, not the archived benchmarks.

### Resume an interrupted run (optional)

Replace `RUN_ID` with the directory printed by the previous run:

```python
%env FCRM_RESUME_RUN=/kaggle/working/VulFusion-AWAF-Kaggle/outputs/table_3_runs/RUN_ID
%run tutorials/table_3.py
%env FCRM_RESUME_RUN=
```

Completed pairs with valid checkpoints and results can be skipped after verifying split hashes. An interrupted model restarts training; epoch-level optimizer resume is not implemented. Preserve the original split snapshot and run directory.

## 5. Table IV — Performance comparison on Big-Vul

### Cell 5

```python
%run tutorials/table_4.py
```

Requires a completed Table III run. Uses its measured Big-Vul results and archived published baseline rows (CodeBERT and GraphCodeBERT). The archived baseline models are not retrained by this tutorial, and their original evaluation protocols may differ.

## 6. Table V — Cross-dataset evaluation

### Cell 6

```python
%run tutorials/table_5.py
```

Requires a completed Table III run and its six best checkpoints, with unchanged data splits. Evaluates both models for each of the six ordered source-to-target dataset combinations, for twelve evaluations. No target fine-tuning is performed. Cross-dataset duplicate overlap has not been fully audited; do not claim leakage-free OOD evaluation without additional checks.

Table IV and V default to the latest completed Table III run. To select a specific completed run:

```python
%env FCRM_RUN=/kaggle/working/VulFusion-AWAF-Kaggle/outputs/table_3_runs/RUN_ID
%run tutorials/table_4.py
%run tutorials/table_5.py
%env FCRM_RUN=
```

## 7. Command reference

| Task | Kaggle command |
|---|---|
| Table II | `%run tutorials/table_2.py` |
| Table III | `%run tutorials/table_3.py` |
| Table IV | `%run tutorials/table_4.py` |
| Table V | `%run tutorials/table_5.py` |
| Smoke test | `%run tutorials/smoke_test.py` |
| Percentage test | `%run tutorials/percentage_test.py --juliet 0.1 --bigvul 0.1 --nvd 0.1 --epochs 1` |
| Update source code | `!git pull origin main` |
| GPU status | `!nvidia-smi` |

Recommended workflow: setup → Table II → one quick test → Table III → Table IV → Table V. The quick tests are optional and do not replace Table III for full experiments.

## 8. Outputs and troubleshooting

| Path (relative to repository root) | Contents |
|---|---|
| `data/processed/` | Preprocessed datasets |
| `data/splits/` | Full experiment data splits |
| `data/input_cache/` | Tokenization and graph input cache |
| `outputs/table_2.csv` | Measured dataset counts |
| `outputs/table_2_timing.json` | Timing history |
| `outputs/table_3_runs/<run>/results_all.csv` | Measured per-model test metrics |
| `outputs/table_3_runs/<run>/table_3_1.csv` | Measured Table III |
| `outputs/table_3_runs/<run>/published_benchmark_table_3.csv` | Archived benchmark values (not current-run metrics) |
| `outputs/table_3_runs/<run>/table_3_2.csv` | Table IV comparison |
| `outputs/table_3_runs/<run>/table_5_cross.csv` | Measured Table V |
| `outputs/table_3_runs/<run>/checkpoints/` | Best validation checkpoints |
| `outputs/table_3_runs/<run>/execution.log` | Training log |
| `outputs/latest_table3_run.txt` | Latest completed full run path |
| `outputs/smoke_tests/<run>/` | Separate technical test results |
| `artifacts/reference_results/` | Original-study reference tables |

For a failed training job, inspect the last lines of the run-specific `execution.log` before modifying code. Replace `RUN_ID` with the actual run directory:

```python
!tail -n 100 outputs/table_3_runs/RUN_ID/execution.log
```

Check the repository working directory and Internet/GPU settings if cloning or initialization fails. Run a small technical test after changing dependencies or models. Do not delete data or checkpoints just to restart a failed training job.

Archived paper tables can also be exported separately:

```python
!python export_paper_tables.py --table all
```

Archived values are not evidence of current-run performance. The corrected graph implementation and available dataset snapshots do not guarantee exact reproduction of the original study.
