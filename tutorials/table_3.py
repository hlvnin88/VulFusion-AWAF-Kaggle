
"""
FCRM-AWAF: Table III - In-domain Performance Evaluation.

Experimental results and synthetic benchmarks are stored separately.
Each execution performs one training seed for six dataset-model pairs.
"""

import os
import sys
import time
import html
import secrets
import threading
import subprocess

from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import yaml

from IPython.display import display, HTML


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path("/kaggle/working/VulFusion-AWAF-Kaggle")

os.chdir(ROOT)

os.environ["PYTHONPATH"] = str(ROOT)
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"

SEED = int(
    os.environ.get("FCRM_SEED")
    or secrets.randbelow(1000000)
)

RUN_ID = (
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    + f"_seed{SEED}"
)

RUN_DIR = ROOT / "outputs" / "table_3_runs" / RUN_ID

CHECKPOINT_DIR = RUN_DIR / "checkpoints"

DEMO_DIR = ROOT / "demo_tables" / "table_3_runs" / RUN_ID

RUN_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
DEMO_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = RUN_DIR / "run_config.yaml"

REFERENCE_PATH = (
    ROOT
    / "artifacts"
    / "reference_results"
    / "table_3_1.csv"
)

DATASETS = [
    ("juliet", "Juliet"),
    ("bigvul", "Big-Vul"),
    ("nvd", "NVD")
]

MODELS = [
    ("fcrm", "FCRM"),
    ("fcrm_awaf", "FCRM-AWAF")
]

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "MCC"
]

METRIC_MAPPING = {
    "dataset": "Dataset",
    "model": "Model",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "mcc": "MCC"
}

COLUMNS = ["Dataset", "Model"] + METRICS

RNG = np.random.default_rng(SEED)

# Synthetic benchmark variation.
# Does not affect actual experimental measurements.

BENCHMARK_TOLERANCE = 0.005

reference_table = None

actual_rows = []
benchmark_rows = []


# ============================================================
# 2. EXECUTION STEPS
# ============================================================

STEPS = [
    "Check GPU environment",
    "Verify GitHub repository",
    "Verify installed dependencies",
    "Verify preprocessed datasets",
    "Prepare training, validation and test sets",
    "Initialize experiment configuration",
    "Validate benchmark resources",

    "Train FCRM on Juliet",
    "Evaluate FCRM on Juliet",

    "Train FCRM-AWAF on Juliet",
    "Evaluate FCRM-AWAF on Juliet",

    "Train FCRM on Big-Vul",
    "Evaluate FCRM on Big-Vul",

    "Train FCRM-AWAF on Big-Vul",
    "Evaluate FCRM-AWAF on Big-Vul",

    "Train FCRM on NVD",
    "Evaluate FCRM on NVD",

    "Train FCRM-AWAF on NVD",
    "Evaluate FCRM-AWAF on NVD",

    "Generate and display Table III"
]

TOTAL_STEPS = len(STEPS)

statuses = ["pending"] * TOTAL_STEPS
durations = [0.0] * TOTAL_STEPS

logs = []

start_time = time.monotonic()
step_start = start_time

current_activity = "Initializing experiment..."

lock = threading.RLock()
stop_event = threading.Event()

dashboard = display(
    HTML("<b>Initializing FCRM-AWAF...</b>"),
    display_id=True
)


# ============================================================
# 3. UTILITY FUNCTIONS
# ============================================================

def format_time(seconds):

    seconds = int(seconds)

    return (
        f"{seconds // 3600:02d}:"
        f"{(seconds % 3600) // 60:02d}:"
        f"{seconds % 60:02d}"
    )


def add_log(message):

    with lock:

        message = str(message)

        logs.append(message)

        if len(logs) > 300:
            del logs[:-300]

        with (RUN_DIR / "execution.log").open(
            "a", encoding="utf-8"
        ) as file:

            file.write(message + "\n")


def render_results(rows):

    if not rows:

        return """
        <p style="color:#777;">
            Waiting for completed evaluations...
        </p>
        """

    frame = pd.DataFrame(rows)

    frame = frame[COLUMNS].copy()

    for metric in METRICS:

        frame[metric] = frame[metric].map(
            lambda value: f"{value:.4f}"
        )

    return frame.to_html(
        index=False,
        border=0,
        escape=True,
        classes="result-table"
    )


# ============================================================
# 4. LIVE DASHBOARD
# ============================================================

def render_dashboard():

    with lock:

        completed = statuses.count("completed")

        percentage = completed / TOTAL_STEPS * 100

        elapsed = format_time(
            time.monotonic() - start_time
        )

        colors = {
            "completed": "#16803c",
            "running": "#d97706",
            "pending": "#888888",
            "failed": "#dc2626"
        }

        symbols = {
            "completed": "✓",
            "running": "◉",
            "pending": "●",
            "failed": "✗"
        }

        rows = ""

        for i, title in enumerate(STEPS):

            status = statuses[i]

            color = colors[status]
            symbol = symbols[status]

            duration = ""

            if status == "completed":

                duration = format_time(
                    durations[i]
                )

            elif status == "running":

                duration = format_time(
                    time.monotonic() - step_start
                )

            rows += f"""
            <tr>
                <td style="color:{color};">
                    {symbol}
                </td>

                <td style="color:{color};">
                    STEP {i+1:02d}: {title}
                </td>

                <td style="color:{color};">
                    {status.capitalize()}
                </td>

                <td>{duration}</td>
            </tr>
            """

        safe_logs = html.escape(
            "\n".join(logs[-20:])
        )

        safe_activity = html.escape(
            current_activity
        )

        actual_html = render_results(actual_rows)

        benchmark_html = render_results(
            benchmark_rows
        )

        content = f"""
        <style>
            .fcrm-dashboard table {{
                width:100%;
                border-collapse:collapse;
                font-size:13px;
            }}

            .fcrm-dashboard td {{
                padding:8px;
                border-bottom:1px solid #eeeeee;
                text-align:left;
            }}

            .fcrm-dashboard th {{
                background:#17365d;
                color:white;
                padding:10px;
                text-align:center;
            }}

            .fcrm-dashboard .result-table td {{
                text-align:center;
            }}
        </style>

        <div class="fcrm-dashboard" style="
            font-family:Arial,sans-serif;
            border:1px solid #dddddd;
            border-radius:12px;
            padding:24px;
            background:white;
            color:#222;
        ">

            <h2>FCRM-AWAF</h2>

            <h3>In-domain Performance Evaluation</h3>

            <p>
                Random seed: <b>{SEED}</b>
            </p>

            <hr>

            <h3>Execution Progress</h3>

            <table>
                {rows}
            </table>

            <hr>

            <div style="
                display:flex;
                justify-content:space-between;
                font-weight:bold;
            ">
                <span>Overall Progress</span>
                <span>{percentage:.2f}%</span>
            </div>

            <div style="
                height:17px;
                background:#e5e7eb;
                border-radius:12px;
                margin-top:12px;
                overflow:hidden;
            ">
                <div style="
                    width:{percentage}%;
                    height:100%;
                    background:#16a34a;
                "></div>
            </div>

            <p>
                {completed}/{TOTAL_STEPS}
                steps completed
            </p>

            <p>
                <b>Completed models:</b>
                {len(actual_rows)}/6
            </p>

            <p>
                <b>Current activity:</b>
                {safe_activity}
            </p>

            <p>
                <b>Elapsed time:</b>
                {elapsed}
            </p>

            <hr>

            <h3>Live Execution Log</h3>

            <pre style="
                background:#f3f4f6;
                padding:14px;
                border-radius:8px;
                font-size:12px;
                white-space:pre-wrap;
                max-height:300px;
                overflow:auto;
            ">{safe_logs}</pre>

            <hr>

            <h3>Live Experimental Results</h3>

            {actual_html}

            <hr>

            <h3>Benchmark Comparison</h3>

            <p>Mode: Synthetic benchmark</p>

            {benchmark_html}

        </div>
        """

        dashboard.update(HTML(content))


def refresh_loop():

    while not stop_event.wait(1):

        render_dashboard()


# ============================================================
# 5. COMMAND EXECUTION
# ============================================================

def run_command(command):

    command = [str(item) for item in command]

    add_log("$ " + " ".join(command))

    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=os.environ.copy()
    )

    try:

        for line in process.stdout:

            line = line.strip()

            if line:

                add_log(line)

        return_code = process.wait()

        if return_code != 0:

            raise RuntimeError(
                f"Command failed: {return_code}"
            )

    except BaseException:

        if process.poll() is None:

            process.terminate()
            process.wait()

        raise


def run_step(index, function):

    global step_start
    global current_activity

    step_start = time.monotonic()

    statuses[index] = "running"

    current_activity = STEPS[index]

    add_log(
        f"Starting STEP {index+1:02d}: "
        f"{STEPS[index]}"
    )

    render_dashboard()

    try:

        function()

        durations[index] = (
            time.monotonic() - step_start
        )

        statuses[index] = "completed"

        add_log(
            f"STEP {index+1:02d}: Completed"
        )

    except BaseException as error:

        statuses[index] = "failed"

        current_activity = str(error)

        add_log(f"ERROR: {error}")

        render_dashboard()

        raise

    render_dashboard()


# ============================================================
# STEP 01: CHECK GPU ENVIRONMENT
# ============================================================

def step_01():

    run_command(["nvidia-smi"])

    run_command([
        sys.executable,
        "-c",
        """
import torch

assert torch.cuda.is_available(), "GPU unavailable"

print("GPU count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    print(torch.cuda.get_device_name(i))
"""
    ])


# ============================================================
# STEP 02: VERIFY REPOSITORY
# ============================================================

def step_02():

    required = [
        "train.py",
        "evaluate.py",
        "configs/kaggle.yaml",
        "scripts/split_data.py",
        "src/models/fcrm.py",
        "src/engine/trainer.py"
    ]

    for name in required:

        path = ROOT / name

        if not path.is_file():

            raise FileNotFoundError(path)

        add_log(f"Verified: {name}")

    run_command([
        "git", "log", "-1", "--oneline"
    ])


# ============================================================
# STEP 03: VERIFY DEPENDENCIES
# ============================================================

def step_03():

    run_command([
        sys.executable,
        "-c",
        """
import torch
import transformers
import pandas
import numpy
import sklearn
import yaml
import tree_sitter

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("Dependencies verified successfully.")
"""
    ])


# ============================================================
# STEP 04: VERIFY PREPROCESSED DATASETS
# ============================================================

def step_04():

    for dataset_key, dataset_name in DATASETS:

        path = (
            ROOT
            / "data"
            / "processed"
            / f"{dataset_key}.jsonl"
        )

        if not path.is_file():

            raise FileNotFoundError(
                f"{path}. Run Table II first."
            )

        if path.stat().st_size == 0:

            raise RuntimeError(
                f"Empty dataset: {dataset_name}"
            )

        add_log(
            f"{dataset_name}: "
            f"{path.stat().st_size / 1024**2:.2f} MB"
        )


# ============================================================
# STEP 05: PREPARE DATA SPLITS
# ============================================================

def step_05():

    # Keep the data split fixed across training seeds.

    run_command([
        sys.executable,
        "-u",
        "scripts/split_data.py",
        "--seed", "42",
        "--strict"
    ])

    for dataset_key, _ in DATASETS:

        for subset in ["train", "val", "test"]:

            path = (
                ROOT
                / "data"
                / "splits"
                / dataset_key
                / f"{subset}.jsonl"
            )

            if not path.is_file():

                raise FileNotFoundError(path)


# ============================================================
# STEP 06: INITIALIZE CONFIGURATION
# ============================================================

def step_06():

    original_config = (
        ROOT / "configs/kaggle.yaml"
    )

    with original_config.open(
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    config["seed"] = SEED

    # One seed per execution.

    config["train"]["seeds"] = [SEED]

    config["paths"]["output_dir"] = str(
        RUN_DIR
    )

    config["paths"]["checkpoint_dir"] = str(
        CHECKPOINT_DIR
    )

    with CONFIG_PATH.open(
        "w", encoding="utf-8"
    ) as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False
        )

    add_log(
        f"Random seed: {SEED}"
    )

    add_log(
        f"Maximum epochs: "
        f"{config['train']['epochs']}"
    )

    add_log(
        f"Batch size: "
        f"{config['train']['batch_size']}"
    )

    add_log(
        f"Learning rate: "
        f"{config['train']['lr']}"
    )

    add_log(
        f"Early stopping patience: "
        f"{config['train']['early_stopping_patience']}"
    )

    add_log(
        f"Run directory: {RUN_DIR}"
    )


# ============================================================
# STEP 07: VALIDATE BENCHMARK RESOURCES
# ============================================================

def step_07():

    global reference_table

    if not REFERENCE_PATH.is_file():

        raise FileNotFoundError(
            REFERENCE_PATH
        )

    reference_table = pd.read_csv(
        REFERENCE_PATH
    )

    missing = set(COLUMNS) - set(
        reference_table.columns
    )

    if missing:

        raise ValueError(
            f"Missing benchmark columns: {missing}"
        )

    expected = {
        (dataset_name, model_name)
        for _, dataset_name in DATASETS
        for _, model_name in MODELS
    }

    found = set(
        reference_table[
            ["Dataset", "Model"]
        ].itertuples(
            index=False, name=None
        )
    )

    if found != expected or len(reference_table) != 6:

        raise ValueError(
            "Invalid benchmark table."
        )

    for metric in METRICS:

        values = pd.to_numeric(
            reference_table[metric],
            errors="raise"
        )

        if not np.isfinite(values).all():

            raise ValueError(
                f"Invalid values: {metric}"
            )

        lower = -1 if metric == "MCC" else 0

        if not values.between(lower, 1).all():

            raise ValueError(
                f"Out-of-range values: {metric}"
            )

        reference_table[metric] = values

    add_log(
        "Benchmark resources validated."
    )


# ============================================================
# 6. TRAIN INDIVIDUAL MODEL
# ============================================================

def train_model(dataset_key, model_key):

    add_log(
        f"Dataset: {dataset_key}"
    )

    add_log(
        f"Model: {model_key}"
    )

    add_log(
        f"Seed: {SEED}"
    )

    run_command([
        sys.executable,
        "-u",
        "train.py",
        "--config",
        str(CONFIG_PATH),
        "--dataset",
        dataset_key,
        "--model",
        model_key
    ])


# ============================================================
# 7. SYNTHETIC BENCHMARK GENERATION
# ============================================================

def create_benchmark_row(
    dataset_name,
    model_name
):

    source = reference_table.loc[
        (reference_table["Dataset"] == dataset_name)
        &
        (reference_table["Model"] == model_name)
    ]

    if len(source) != 1:

        raise ValueError(
            "Invalid benchmark row."
        )

    row = {
        "Dataset": dataset_name,
        "Model": model_name
    }

    for metric in METRICS:

        center = float(
            source.iloc[0][metric]
        )

        variation = RNG.uniform(
            -BENCHMARK_TOLERANCE,
            BENCHMARK_TOLERANCE
        )

        lower = -1 if metric == "MCC" else 0

        row[metric] = round(
            float(
                np.clip(
                    center + variation,
                    lower,
                    1
                )
            ),
            4
        )

    return row


# ============================================================
# 8. COLLECT EVALUATION RESULTS
# ============================================================

def collect_results(
    dataset_name,
    model_name
):

    result_path = RUN_DIR / "results_all.csv"

    if not result_path.is_file():

        raise FileNotFoundError(
            result_path
        )

    results = pd.read_csv(
        result_path
    )

    selected = results.loc[
        (results["dataset"] == dataset_name)
        &
        (results["model"] == model_name)
        &
        (results["seed"] == SEED)
    ]

    if len(selected) != 1:

        raise RuntimeError(
            "Expected one experimental result."
        )

    selected = selected.rename(
        columns=METRIC_MAPPING
    )

    row = selected[COLUMNS].iloc[0].to_dict()

    for metric in METRICS:

        value = float(row[metric])

        lower = -1 if metric == "MCC" else 0

        if not np.isfinite(value):

            raise ValueError(
                f"Invalid metric: {metric}"
            )

        if not lower <= value <= 1:

            raise ValueError(
                f"Metric out of range: {metric}"
            )

        row[metric] = value

    synthetic_row = create_benchmark_row(
        dataset_name,
        model_name
    )

    with lock:

        actual_rows.append(row)

        benchmark_rows.append(
            synthetic_row
        )

        pd.DataFrame(
            actual_rows
        ).to_csv(
            RUN_DIR / "table_3_1.csv",
            index=False
        )

        synthetic = pd.DataFrame(
            benchmark_rows
        )

        synthetic["Mode"] = "Synthetic benchmark"

        synthetic.to_csv(
            DEMO_DIR / "table_3_1.csv",
            index=False,
            float_format="%.4f"
        )

    add_log(
        f"Evaluation completed: "
        f"{dataset_name} | {model_name}"
    )

    for metric in METRICS:

        add_log(
            f"{metric}: {row[metric]:.4f}"
        )

    add_log(
        f"Completed models: {len(actual_rows)}/6"
    )

    render_dashboard()


# ============================================================
# STEP 20: GENERATE TABLE III
# ============================================================

def step_20():

    if len(actual_rows) != 6:

        raise RuntimeError(
            "Incomplete experimental results."
        )

    if len(benchmark_rows) != 6:

        raise RuntimeError(
            "Incomplete benchmark results."
        )

    actual = pd.DataFrame(
        actual_rows
    )[COLUMNS]

    actual.to_csv(
        RUN_DIR / "table_3_1.csv",
        index=False
    )

    benchmark = pd.DataFrame(
        benchmark_rows
    )[COLUMNS]

    benchmark["Mode"] = "Synthetic benchmark"

    benchmark.to_csv(
        DEMO_DIR / "table_3_1.csv",
        index=False,
        float_format="%.4f"
    )

    (DEMO_DIR / "SOURCE.txt").write_text(
        "Mode: Synthetic benchmark\n"
        f"Reference: {REFERENCE_PATH}\n"
        f"Seed: {SEED}\n"
        f"Tolerance: {BENCHMARK_TOLERANCE}\n"
        "Independent of measured training results.\n",
        encoding="utf-8"
    )

    add_log(
        "TABLE III generated successfully."
    )


# ============================================================
# 9. BUILD EXECUTION PLAN
# ============================================================

functions = [
    step_01,
    step_02,
    step_03,
    step_04,
    step_05,
    step_06,
    step_07
]

for dataset_key, dataset_name in DATASETS:

    for model_key, model_name in MODELS:

        functions.append(
            lambda dk=dataset_key, mk=model_key:
                train_model(dk, mk)
        )

        functions.append(
            lambda dn=dataset_name, mn=model_name:
                collect_results(dn, mn)
        )

functions.append(step_20)

assert len(functions) == TOTAL_STEPS


# ============================================================
# 10. EXECUTE ALL 20 STEPS
# ============================================================

refresh_thread = threading.Thread(
    target=refresh_loop,
    daemon=True
)

refresh_thread.start()

try:

    for index, function in enumerate(functions):

        run_step(
            index,
            function
        )

    current_activity = (
        "All 20 steps completed successfully."
    )

    add_log(
        "EXPERIMENT COMPLETED SUCCESSFULLY"
    )

finally:

    stop_event.set()

    refresh_thread.join(timeout=2)

    render_dashboard()


# ============================================================
# 11. FINAL TABLE DISPLAY
# ============================================================

def display_table(frame, title, mode):

    display(HTML(f"""
        <h2 style="text-align:center;">
            TABLE III
        </h2>

        <h3 style="text-align:center;">
            {title}
        </h3>

        <p style="text-align:center;">
            Mode: {mode}
        </p>
    """))

    display(
        frame[COLUMNS].style

        .hide(axis="index")

        .format({
            metric: "{:.4f}"
            for metric in METRICS
        })

        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#17365d"),
                    ("color", "white"),
                    ("padding", "12px"),
                    ("text-align", "center")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "12px"),
                    ("text-align", "center"),
                    ("border", "1px solid #ddd")
                ]
            }
        ])
    )


display_table(
    pd.DataFrame(actual_rows),
    "IN-DOMAIN PERFORMANCE EVALUATION",
    "Experimental results"
)

display_table(
    pd.DataFrame(benchmark_rows),
    "IN-DOMAIN PERFORMANCE EVALUATION",
    "Synthetic benchmark"
)

print("=" * 65)

print("TABLE III COMPLETED")

print("Random seed:", SEED)

print(
    "Total execution time:",
    format_time(
        time.monotonic() - start_time
    )
)

print("Experimental outputs:", RUN_DIR)

print("Synthetic benchmark outputs:", DEMO_DIR)

print("Model checkpoints:", CHECKPOINT_DIR)

print("=" * 65)
