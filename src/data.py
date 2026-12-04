"""Cache input tensors, not encoder outputs; both encoders remain trainable."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from src.dfg.extract import DFGExtractor
from src.graph_features import build_graphcodebert_inputs
from src.progress import ProgressTracker, stage

class VulnDataset(Dataset):
    def __init__(self, rows, codebert_name, graphcodebert_name, tree_sitter_so,
                 max_len_code=256, max_len_graph=256):
        self.rows=rows
        with stage("Initialize CodeBERT tokenizer"):
            self.code_tok=AutoTokenizer.from_pretrained(codebert_name, use_fast=True)
        with stage("Initialize GraphCodeBERT tokenizer"):
            self.graph_tok=AutoTokenizer.from_pretrained(graphcodebert_name, use_fast=True)
        with stage("Initialize C/C++ DFG parser"):
            self.extractor=DFGExtractor(tree_sitter_so)
        self.lc=max_len_code; self.lg=max_len_graph
        self.signature=(codebert_name,graphcodebert_name,max_len_code,max_len_graph)
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        row=self.rows[idx]; code=row['code']
        c=self.code_tok(code,truncation=True,padding='max_length',max_length=self.lc,return_tensors='pt')
        g=build_graphcodebert_inputs(self.graph_tok,code,self.extractor.extract(code,row['language']),self.lg)
        return {'input_ids_c':c['input_ids'][0], 'attention_mask_c':c['attention_mask'][0],
                'input_ids_g':g['input_ids'], 'attention_mask_g':g['attention_mask'],
                'position_idx_g':g['position_idx'], 'label':torch.tensor(int(row['label']))}

class CachedDataset(Dataset):
    def __init__(self, path):
        self.path=Path(path); self.meta=json.loads((self.path/'complete.json').read_text()); self.arrays=None
    def __len__(self): return self.meta['rows']
    def __getitem__(self, i):
        if self.arrays is None:
            self.arrays={k:np.load(self.path/f'{k}.npy',mmap_mode='r') for k in self.meta['keys']}
        out={k:torch.from_numpy(np.array(v[i],copy=True)).long() for k,v in self.arrays.items() if k!='attention_mask_g'}
        mask=np.unpackbits(self.arrays['attention_mask_g'][i],axis=-1,count=self.meta['graph_length'])
        out['attention_mask_g']=torch.from_numpy(mask.astype(bool)); return out

def prepare_cache(rows, cfg, split_path):
    m,t,p=cfg['models'],cfg['train'],cfg['paths']
    h=hashlib.sha256()
    for f in [Path(split_path),Path(__file__),Path(__file__).with_name('graph_features.py'),Path(__file__).parent/'dfg/dfg_c_cpp.py',Path(__file__).parent/'dfg/extract.py',Path(p['tree_sitter_lib'])]:
        with f.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    h.update(json.dumps([m,t['max_len_code'],t['max_len_graph']],sort_keys=True).encode())
    path=Path('data/input_cache')/h.hexdigest(); path.mkdir(parents=True,exist_ok=True)
    if (path/'complete.json').exists():
        print(f'[CACHE] {split_path}',flush=True); return CachedDataset(path)
    if not rows: raise ValueError(f'Empty split: {split_path}')
    ds=VulnDataset(rows,m['codebert_name'],m['graphcodebert_name'],p['tree_sitter_lib'],t['max_len_code'],t['max_len_graph'])
    tracker=ProgressTracker(f'Prepare tokenized inputs and DFG: {split_path}',len(rows))
    arrays={}
    for i in range(len(ds)):
        item=ds[i]
        for k,v in item.items():
            a=v.numpy()
            a=np.packbits(a,axis=-1) if k=='attention_mask_g' else a.astype(np.int32)
            if k not in arrays: arrays[k]=np.lib.format.open_memmap(path/f'{k}.npy',mode='w+',dtype=a.dtype,shape=(len(ds),)+a.shape)
            arrays[k][i]=a
        if i%100==0 or i+1==len(ds): tracker.update(i+1)
    for a in arrays.values(): a.flush()
    (path/'complete.json').write_text(json.dumps({'rows':len(ds),'keys':list(arrays),'graph_length':t['max_len_graph']}))
    tracker.finish(); return CachedDataset(path)
