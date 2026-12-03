
"""
FCRM-AWAF: Reference tables for classroom exercises.
"""

from pathlib import Path
import argparse
import pandas as pd
from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

SOURCE_DIR = ROOT / "artifacts" / "reference_results"

OUTPUT_DIR = ROOT / "demo_tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TABLES = {
    "II": "table_2.csv",
    "III": "table_3_1.csv",
    "IV": "table_3_2.csv",
    "V": "table_5_cross.csv"
}

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC"
]


# ============================================================
# 2. LOAD REFERENCE TABLES
# ============================================================

def load_table(number):

    path = SOURCE_DIR / TABLES[number]

    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


# ============================================================
# 3. TABLE II: DATASET STATISTICS
# ============================================================

def generate_table_2():

    table = load_table("II")

    assert (
        table["Vulnerable"]
        + table["Non-vulnerable"]
        == table["Total Samples"]
    ).all()

    return table


# ============================================================
# 4. TABLE III: IN-DOMAIN PERFORMANCE
# ============================================================

def generate_table_3():

    table = load_table("III")

    assert len(table) == 6

    return table


# ============================================================
# 5. TABLE IV: PERFORMANCE COMPARISON
# ============================================================

def generate_table_4(table_3):

    table = load_table("IV")

    for model in ["FCRM", "FCRM-AWAF"]:

        source = table_3.loc[
            (table_3["Dataset"] == "Big-Vul")
            & (table_3["Model"] == model)
        ]

        if len(source) != 1:
            raise ValueError(
                f"Invalid Big-Vul result: {model}"
            )

        for metric in METRICS:

            table.loc[
                table["Model"] == model,
                metric
            ] = source.iloc[0][metric]

    return table


# ============================================================
# 6. TABLE V: CROSS-DATASET PERFORMANCE
# ============================================================

def generate_table_5():

    table = load_table("V")

    assert len(table) == 6

    return table


# ============================================================
# 7. EXPORT ALL TABLES
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--table",
        choices=["2", "3", "4", "5", "all"],
        default="all"
    )

    args = parser.parse_args()

    print("=" * 65)
    print("FCRM-AWAF: REFERENCE TABLE GENERATION")
    print("=" * 65)

    table_3 = generate_table_3()

    generators = {
        "II": generate_table_2,
        "III": lambda: table_3,
        "IV": lambda: generate_table_4(table_3),
        "V": generate_table_5
    }

    mapping = {
        "2": "II",
        "3": "III",
        "4": "IV",
        "5": "V"
    }

    selected = (
        list(TABLES)
        if args.table == "all"
        else [mapping[args.table]]
    )

    for number in tqdm(
        selected,
        desc="Generating reference tables",
        unit="table"
    ):

        table = generators[number]()

        path = OUTPUT_DIR / TABLES[number]

        table.to_csv(path, index=False)

        tqdm.write(
            f"TABLE {number}: Completed"
        )

        tqdm.write(str(path))

    (OUTPUT_DIR / "SOURCE.txt").write_text(
        "Reference data for classroom exercises.\n"
        "Not results of the current training run.\n",
        encoding="utf-8"
    )

    print("=" * 65)
    print("REFERENCE TABLE GENERATION COMPLETED")
    print("Overall Progress: 100%")
    print("=" * 65)


if __name__ == "__main__":
    main()
