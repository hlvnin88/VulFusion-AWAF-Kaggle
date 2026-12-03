
"""
FCRM-AWAF: Export reference tables.
Supports Table II, III, IV and V.
"""

from pathlib import Path
import argparse
import shutil
import csv
from tqdm import tqdm


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

SOURCE_DIR = ROOT / "artifacts" / "reference_results"

DEFAULT_OUTPUT = ROOT / "paper_tables"


# ============================================================
# 2. TABLE CONFIGURATION
# ============================================================

TABLES = {
    "2": "table_2.csv",
    "3": "table_3_1.csv",
    "4": "table_3_2.csv",
    "5": "table_5_cross.csv"
}


# ============================================================
# 3. COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="FCRM-AWAF Table Export"
)

parser.add_argument(
    "--table",
    choices=["2", "3", "4", "5", "all"],
    default="all"
)

parser.add_argument(
    "--out",
    default=str(DEFAULT_OUTPUT)
)

args = parser.parse_args()

OUTPUT_DIR = Path(args.out).resolve()

EXPERIMENT_DIR = (ROOT / "outputs").resolve()

if (
    OUTPUT_DIR == EXPERIMENT_DIR
    or EXPERIMENT_DIR in OUTPUT_DIR.parents
):
    parser.error(
        "Reference tables must not overwrite experimental results."
    )

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 4. SELECT TABLES
# ============================================================

if args.table == "all":
    selected = list(TABLES.items())
else:
    selected = [
        (args.table, TABLES[args.table])
    ]


# ============================================================
# 5. EXPORT TABLES
# ============================================================

print("=" * 65)
print("FCRM-AWAF: TABLE EXPORT")
print("=" * 65)

for number, filename in tqdm(
    selected,
    total=len(selected),
    desc="Exporting reference tables",
    unit="table",
    ncols=90
):

    source = SOURCE_DIR / filename
    destination = OUTPUT_DIR / filename

    if not source.is_file():
        raise FileNotFoundError(source)

    with source.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        rows = list(csv.reader(file))

        if len(rows) < 2:
            raise ValueError(
                f"Invalid table: {filename}"
            )

    shutil.copyfile(
        source,
        destination
    )

    if source.read_bytes() != destination.read_bytes():
        raise RuntimeError(
            f"Table verification failed: {filename}"
        )

    tqdm.write(
        f"Table {number}: Completed"
    )

    tqdm.write(
        f"Output: {destination}"
    )


# ============================================================
# 6. RECORD DATA SOURCE
# ============================================================

(OUTPUT_DIR / "SOURCE.txt").write_text(
    "Reference tables from the supplied repository.\n"
    "These values are independent of new experimental runs.\n",
    encoding="utf-8"
)


# ============================================================
# 7. COMPLETION
# ============================================================

print("=" * 65)
print("TABLE EXPORT COMPLETED SUCCESSFULLY")
print("Overall Progress: 100%")
print(f"Output directory: {OUTPUT_DIR}")
print("=" * 65)
