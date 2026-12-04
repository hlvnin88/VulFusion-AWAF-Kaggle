"""Quick technical smoke test; not a full research experiment.
Run after Table II and fixed data splitting in an IPython/Kaggle notebook.
"""
import os
import argparse
import sys
import json
import math
import random
from pathlib import Path
from datetime import datetime

import pandas as pd
import yaml
from IPython.display import display

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tutorials.monitor import Monitor, show_table


def main():
    parser = argparse.ArgumentParser(description="Percentage-based pipeline test; not full-data research results")
    def percent(value):
        x = float(value)
        if not math.isfinite(x) or not 0 < x <= 100:
            raise argparse.ArgumentTypeError("Percentage must be greater than 0 and at most 100")
        return x
    parser.add_argument('--juliet', type=percent, default=1.0)
    parser.add_argument('--bigvul', type=percent, default=1.0)
    parser.add_argument('--nvd', type=percent, default=1.0)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.seed < 2**32:
        parser.error('epochs must be positive and seed must be in [0, 2**32)')
    percentages = {d: getattr(args, d) for d in ('juliet', 'bigvul', 'nvd')}
    os.chdir(ROOT)
    run = ROOT / 'outputs' / 'smoke_tests' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True)
    splits = run / 'splits'
    seed = args.seed
    datasets = {'juliet': 'Juliet', 'bigvul': 'Big-Vul', 'nvd': 'SecVulEval'}
    models = {'fcrm': 'FCRM', 'fcrm_awaf': 'FCRM-AWAF'}
    subsets = ('train', 'val', 'test')
    sampling_report = []
    rng = random.Random(seed)
    cfg = yaml.safe_load((ROOT / 'configs/kaggle.yaml').read_text())
    source_root = ROOT / cfg['paths']['split_data_dir']
    if not all((source_root / d / f'{s}.jsonl').is_file() for d in datasets for s in subsets):
        import subprocess
        subprocess.run([sys.executable, '-u', 'scripts/split_data.py', '--seed', '42', '--strict'], cwd=ROOT, check=True)
    for dataset in datasets:
        target = splits / dataset
        target.mkdir(parents=True, exist_ok=True)
        for subset in subsets:
            source = source_root / dataset / f'{subset}.jsonl'
            with source.open(encoding='utf-8') as f:
                rows = [json.loads(line) for line in f if line.strip()]
            negative = [r for r in rows if int(r['label']) == 0]
            positive = [r for r in rows if int(r['label']) == 1]
            if not negative or not positive or len(negative) + len(positive) != len(rows):
                raise ValueError(f'Invalid or missing binary class: {dataset}/{subset}')
            fraction = percentages[dataset] / 100
            n = max(2, min(len(rows), round(len(rows) * fraction)))
            n_pos = max(1, n - len(negative), min(len(positive), n - 1, round(n * len(positive) / len(rows))))
            n_neg = n - n_pos
            selected = rng.sample(negative, n_neg) + rng.sample(positive, n_pos)
            sampling_report.append({'Dataset': datasets[dataset], 'Split': subset,
                'Requested percent': percentages[dataset], 'Original samples': len(rows),
                'Selected samples': len(selected), 'Actual percent': 100 * len(selected) / len(rows),
                'Vulnerable': n_pos, 'Non-vulnerable': n_neg})
            rng.shuffle(selected)
            with (target / f'{subset}.jsonl').open('w', encoding='utf-8') as f:
                for row in selected:
                    f.write(json.dumps(row) + '\n')
            print(dataset, subset, len(selected), 'samples')
    pd.DataFrame(sampling_report).to_csv(run / 'sampling_report.csv', index=False)
    display(pd.DataFrame(sampling_report))
    cfg['seed'] = seed
    cfg['train'].update(seeds=[seed], epochs=args.epochs)
    cfg['paths'].update(split_data_dir=str(splits), output_dir=str(run), checkpoint_dir=str(run / 'checkpoints'))
    config = run / 'run_config.yaml'
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    pairs = [(d,m) for d in datasets for m in models]
    cross_pairs = [(s,t,m) for s in datasets for t in datasets if s != t for m in models]
    train_jobs = [f'{datasets[d]} — {models[m]}' for d,m in pairs]
    cross_jobs = [f'{datasets[s]} → {datasets[t]} | {models[m]}' for s,t,m in cross_pairs]
    jobs = train_jobs + ['Export Tables III and IV'] + cross_jobs + ['Export Table V']
    mon = Monitor('FCRM-AWAF — Percentage-based Pipeline Test', jobs, run / 'execution.log')
    mon.epochs = args.epochs
    def count_batches(d,s):
        with (splits / d / f'{s}.jsonl').open('rb') as f:
            return math.ceil(sum(1 for _ in f) / cfg['train']['batch_size'])
    work = {job: {phase: count_batches(d,s) for phase,s in [('Training','train'),('Validation','val'),('Testing','test')]} for job,(d,m) in zip(train_jobs,pairs)}
    work.update({job: {'Training':0,'Validation':0,'Testing':count_batches(t,'test')} for job,(s,t,m) in zip(cross_jobs,cross_pairs)})
    mon.set_work(work)
    errors = []
    def execute(job, command):
        try:
            mon.run(job, command)
            return True
        except Exception as error:
            errors.append({'Job':job,'Error':str(error)})
            print(f'[FAILED] {job}: {error}')
            return False
    try:
        for job,(d,m) in zip(train_jobs,pairs):
            execute(job,[sys.executable,'-u','train.py','--config',config,'--dataset',d,'--model',m])
        execute('Export Tables III and IV',[sys.executable,'-u','evaluate.py','--config',config,'--skip_cross'])
        cross_results = []
        for job,(s,t,m) in zip(cross_jobs,cross_pairs):
            output = run / 'cross_pairs' / f'{s}_{t}_{m}.json'
            if execute(job,[sys.executable,'-u','scripts/evaluate_cross_pair.py','--config',config,'--source',s,'--target',t,'--model',m,'--out',output]):
                cross_results.append(json.loads(output.read_text()))
                pd.DataFrame(cross_results).to_csv(run / 'cross_results_all.csv',index=False)
        if cross_results:
            summary = []
            for s in datasets:
                for t in datasets:
                    if s == t:
                        continue
                    row = {'Train Dataset':datasets[s],'Test Dataset':datasets[t]}
                    for m in models:
                        values = [r['f1'] for r in cross_results if r['source']==s and r['target']==t and r['model']==m]
                        row[f'{models[m]} (F1-score)'] = values[0] if values else None
                    summary.append(row)
            pd.DataFrame(summary).to_csv(run / 'table_5_cross.csv',index=False)
        complete = len(cross_results)==len(cross_pairs)
        mon.states['Export Table V'].update(status='Completed' if complete else 'Failed',elapsed=0)
        if not complete:
            errors.append({'Job':'Export Table V','Error':'Incomplete cross-dataset results'})
    finally:
        mon.close()
    for filename,title in [('table_3_1.csv','TABLE III'),('table_3_2.csv','TABLE IV'),('table_5_cross.csv','TABLE V')]:
        path = run / filename
        if path.exists():
            show_table(path,title+' — Subset Test Results')
    print('SMOKE TEST SUMMARY')
    report = pd.DataFrame([{'Job':job,'Status':mon.states[job]['status']} for job in jobs])
    report.to_csv(run / 'smoke_test_summary.csv',index=False)
    display(report)
    if errors:
        pd.DataFrame(errors).to_csv(run / 'smoke_test_errors.csv',index=False)
        display(pd.DataFrame(errors))
        print('Some tests failed. Check:',run / 'execution.log')
    else:
        print('ALL SMOKE TEST JOBS PASSED')
    print('Output directory:',run)
    print('Subset test only: not full-data research results. Table IV includes published baseline values.')
    if errors:
        raise RuntimeError(f'{len(errors)} smoke-test jobs failed; see {run}')


if __name__ == '__main__':
    main()
