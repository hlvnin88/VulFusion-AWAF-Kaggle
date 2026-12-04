"""One seed, six independent full fine-tuning experiments."""
import os,sys,secrets,json,math,hashlib
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0,str(ROOT))
from tutorials.monitor import Monitor, show_table
import yaml
import pandas as pd

PAIRS=[(d,n,m,k) for d,n in [('juliet','Juliet'),('bigvul','Big-Vul'),('nvd','SecVulEval (NVD substitute)')] for m,k in [('fcrm','FCRM'),('fcrm_awaf','FCRM-AWAF')]]

def main():
    resume=os.getenv('FCRM_RESUME_RUN','').strip()
    run=Path(resume).resolve() if resume else ROOT/'outputs/table_3_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if resume and (ROOT/'outputs/table_3_runs').resolve() not in run.parents: raise ValueError('Resume path must be under outputs/table_3_runs')
    run.mkdir(parents=True,exist_ok=True); config=run/'run_config.yaml'
    print('Run directory:',run,flush=True)
    if resume:
        cfg=yaml.safe_load(config.read_text()); seed=cfg['seed']
    else:
        cfg=yaml.safe_load((ROOT/'configs/kaggle.yaml').read_text()); seed=int(os.getenv('FCRM_SEED') or secrets.randbelow(2**31)); cfg['seed']=seed; cfg['train']['seeds']=[seed]
        cfg['paths'].update(output_dir=str(run),checkpoint_dir=str(run/'checkpoints')); config.write_text(yaml.safe_dump(cfg,sort_keys=False))
    for d,_,_,_ in PAIRS:
        if not (ROOT/f'data/processed/{d}.jsonl').is_file(): raise FileNotFoundError('Run tutorials/table_2.py first')
    names=[f'{n} — {k}' for _,n,_,k in PAIRS]; jobs=['Verify GPU','Prepare fixed data splits']+names+['Export Table III']
    mon=Monitor('TABLE III — Full fine-tuning and test evaluation',jobs,run/'execution.log')
    try:
        mon.run(jobs[0],['nvidia-smi']); mon.run(jobs[1],[sys.executable,'-u','scripts/split_data.py','--seed','42','--strict'])
        split_hash={}
        for p in sorted((ROOT/'data/splits').glob('*/*.jsonl')):
            h=hashlib.sha256()
            with p.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
            split_hash[str(p.relative_to(ROOT))]=h.hexdigest()
        manifest=run/'split_hashes.json'
        if resume and json.loads(manifest.read_text())!=split_hash: raise RuntimeError('Data changed; start a new run')
        manifest.write_text(json.dumps(split_hash,indent=2)); config.write_text(yaml.safe_dump(cfg,sort_keys=False))
        bs=cfg['train']['batch_size']; mon.epochs=cfg['train']['epochs']; work={}
        for (d,n,m,k),name in zip(PAIRS,names):
            counts={phase:sum(1 for _ in (ROOT/f'data/splits/{d}/{subset}.jsonl').open('rb')) for phase,subset in [('Training','train'),('Validation','val'),('Testing','test')]}; work[name]={p:math.ceil(v/bs) for p,v in counts.items()}
        mon.set_work(work)
        for (d,n,m,k),name in zip(PAIRS,names):
            csv=run/'results_all.csv'; label=n
            if resume and csv.exists():
                df=pd.read_csv(csv); old=df[(df.dataset==label)&(df.model==k)&(df.seed==seed)]
                if len(old)==1 and (run/'checkpoints'/f'{d}_{m}_seed{seed}.pt').exists():
                    mon.rows.append(old.iloc[0].to_dict()); mon.states[name].update(status='Completed',elapsed=0); continue
            mon.run(name,[sys.executable,'-u','train.py','--config',config,'--dataset',d,'--model',m])
        mon.run(jobs[-1],[sys.executable,'-u','evaluate.py','--config',config,'--skip_cross'])
        (ROOT/'outputs/latest_table3_run.txt').write_text(str(run)); show_table(run/'table_3_1.csv','TABLE III — Measured test results (one seed)'); print('Seed:',seed,'\nRun:',run)
    finally: mon.close()

if __name__=='__main__': main()
