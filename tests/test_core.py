"""Offline unit checks; no real training or dataset download."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from src.models.awaf import AWAFModule
from src.graph_features import build_graphcodebert_inputs
from src.metrics import compute_metrics
from scripts.preprocess_data import process

class MockTokenizer:
    pad_token_id=1; cls_token_id=0; sep_token_id=2; unk_token_id=3
    def __call__(self,code,**kw):
        return {'input_ids':[4,5,6], 'offset_mapping':[(0,1),(2,3),(4,5)]}

x=torch.tensor([[1.,2.],[3.,4.]]); y=torch.tensor([[5.,6.],[7.,8.]])
a=AWAFModule(2)
with torch.no_grad():
    a.proj.weight.zero_(); a.proj.bias.zero_()
f,w=a(x,y)
assert torch.allclose(w,torch.full((2,),.5))
assert torch.allclose(f,(x+y)/2)
with torch.no_grad(): a.proj.weight.fill_(.2)
f,w=a(x,y)
assert w[0]!=w[1] and torch.allclose(f,w[:,None]*x+(1-w[:,None])*y)
q=build_graphcodebert_inputs(MockTokenizer(),'x = x',{'dfg':[('x',0,[]),('x',1,[0])],'byte_spans':[(0,1),(4,5)]},16)
mask=q['attention_mask']; pos=q['position_idx']; nodes=(pos==0).nonzero().flatten()
assert len(nodes)==2 and mask[nodes[1],nodes[0]] and mask[nodes[0],1] and mask[nodes[1],3]
assert mask.shape==(16,16) and mask.dtype==torch.bool
packed=np.packbits(mask.numpy(),axis=-1); assert np.array_equal(np.unpackbits(packed,axis=-1,count=16).astype(bool),mask.numpy())
assert compute_metrics([0,1],[.1,.9])['f1']==1
assert process([{'code':'int a = 100;', 'label':0,'language':'c'},{'code':'int a = 100;', 'label':1,'language':'c'}])==[]
print('PASS: AWAF, graph attention links, bit-packed masks, metrics, duplicate conflicts')
