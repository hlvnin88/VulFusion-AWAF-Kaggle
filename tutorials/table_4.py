"""Table IV: archived external baselines and measured Big-Vul results."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0,str(ROOT))
from tutorials.monitor import show_table
if __name__=='__main__':
    run=Path(os.getenv('FCRM_RUN') or (ROOT/'outputs/latest_table3_run.txt').read_text().strip())
    show_table(run/'table_3_2.csv','TABLE IV — Published baselines [23] and measured Big-Vul results')
