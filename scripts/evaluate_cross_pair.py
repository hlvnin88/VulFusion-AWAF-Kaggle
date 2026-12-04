"""Evaluate one source checkpoint on a different dataset's test split."""
import argparse, json
from pathlib import Path
import torch
from train import build_model
from evaluate import get_test_loader
from src.engine.trainer import evaluate
from src.utils import load_yaml, set_seed
from src.progress import stage, emit

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--source',required=True,choices=['juliet','bigvul','nvd']); p.add_argument('--target',required=True,choices=['juliet','bigvul','nvd']); p.add_argument('--model',required=True,choices=['fcrm','fcrm_awaf']); p.add_argument('--out',required=True); a=p.parse_args()
    if a.source==a.target: raise ValueError('Source and target must differ')
    cfg=load_yaml(a.config); seed=int(cfg['train']['seeds'][0]); set_seed(seed)
    device=cfg['device'] if torch.cuda.is_available() else 'cpu'
    loader=get_test_loader(cfg['paths']['split_data_dir'],a.target,cfg)
    model,label=build_model(a.model,cfg)
    with stage('Load source best checkpoint'):
        ckpt=Path(cfg['paths']['checkpoint_dir'])/f'{a.source}_{a.model}_seed{seed}.pt'
        model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)); model=model.to(device)
        if str(device).startswith('cuda') and torch.cuda.device_count()>1 and cfg['train'].get('multi_gpu',True): model=torch.nn.DataParallel(model)
    _,metrics=evaluate(model,loader,device)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'source':a.source,'target':a.target,'model':a.model,'seed':seed,**metrics},indent=2)); print('Measured cross-dataset F1:',metrics['f1'],flush=True)
