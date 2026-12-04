"""Twelve source-checkpoint / target-test evaluations; no target fine-tuning."""
import os,sys,json,hashlib,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0,str(ROOT))
from tutorials.monitor import Monitor, show_table
import pandas as pd
import yaml

if __name__=='__main__':
    run=Path(os.getenv('FCRM_RUN') or (ROOT/'outputs/latest_table3_run.txt').read_text().strip()).resolve()
    manifest=json.loads((run/'split_hashes.json').read_text())
    for rel, expected in manifest.items():
        with (ROOT/rel).open('rb') as stream:
            h=hashlib.sha256()
            for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
        if h.hexdigest()!=expected: raise RuntimeError('Split snapshot changed: '+rel)
    cfg=yaml.safe_load((run/'run_config.yaml').read_text()); batch=cfg['train']['batch_size']
    labels={'juliet':'Juliet','bigvul':'Big-Vul','nvd':'SecVulEval (NVD substitute)'}
    models={'fcrm':'FCRM','fcrm_awaf':'FCRM-AWAF'}
    pairs=[(s,t,m) for s in labels for t in labels if s!=t for m in models]
    jobs=[f'{labels[s]} → {labels[t]} | {models[m]}' for s,t,m in pairs]
    mon=Monitor('TABLE V — Cross-dataset evaluation',jobs,run/'cross_execution.log')
    try:
        counts={}
        for t in labels:
            with (ROOT/f'data/splits/{t}/test.jsonl').open('rb') as stream: counts[t]=math.ceil(sum(1 for _ in stream)/batch)
        mon.set_work({job:{'Training':0,'Validation':0,'Testing':counts[t]} for job,(s,t,m) in zip(jobs,pairs)})
        all_rows=[]
        for job,(s,t,m) in zip(jobs,pairs):
            dest=run/'cross_pairs'/f'{s}_{t}_{m}.json'
            mon.run(job,[sys.executable,'-u','scripts/evaluate_cross_pair.py','--config',run/'run_config.yaml','--source',s,'--target',t,'--model',m,'--out',dest]); all_rows.append(json.loads(dest.read_text()))
            pd.DataFrame(all_rows).to_csv(run/'cross_results_all.csv',index=False)
            summary=[]
            for src in labels:
                for tgt in labels:
                    if src==tgt: continue
                    vals={r['model']:r['f1'] for r in all_rows if r['source']==src and r['target']==tgt}
                    if vals: summary.append({'Train Dataset':labels[src],'Test Dataset':labels[tgt],**{f'{name} (F1-score)':vals.get(k) for k,name in models.items()}})
            pd.DataFrame(summary).to_csv(run/'table_5_cross.csv',index=False)
        show_table(run/'table_5_cross.csv','TABLE V — Measured cross-dataset test F1')
    finally: mon.close()
