"""Export archived paper tables, independently of any new training run."""
from pathlib import Path
import shutil
import argparse

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--out', default='paper_tables')
a = p.parse_args()
root = Path(__file__).resolve().parent
out = Path(a.out).resolve()
if out == (root / 'outputs').resolve() or (root / 'outputs').resolve() in out.parents:
    p.error('Reference tables must not overwrite experimental outputs')
out.mkdir(parents=True, exist_ok=True)
for name in ('table_2.csv', 'table_3_1.csv', 'table_3_2.csv', 'table_5_cross.csv'):
    shutil.copyfile(root / 'artifacts' / 'reference_results' / name, out / name)
    print(f'Archived paper table: {out / name}')
(out / 'SOURCE.txt').write_text('Archived tables from the supplied repository; not metrics from a new training run.\n', encoding='utf-8')
