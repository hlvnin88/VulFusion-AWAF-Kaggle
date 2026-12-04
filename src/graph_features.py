"""Graph-guided input construction using approximate C/C++ define-use edges."""
import numpy as np
import torch


def build_graphcodebert_inputs(tokenizer, code, dfg_info, max_len=256):
    enc = tokenizer(code, add_special_tokens=False, return_offsets_mapping=True,
                    truncation=True, max_length=max_len-2)
    ids, offsets = enc['input_ids'], enc['offset_mapping']
    # Tree-sitter byte offsets -> Python character offsets -> BPE token spans.
    byte_to_char = {0: 0}
    b = 0
    for i, c in enumerate(code):
        b += len(c.encode('utf-8')); byte_to_char[b] = i+1
    spans = dfg_info.get('byte_spans', [])
    nodes = []
    # Reserve up to 64 slots for graph nodes; only retain nodes with visible code.
    limit = max_len-2-min(64, len(spans), max_len//4)
    ids, offsets = ids[:limit], offsets[:limit]
    for name, idx, deps in dfg_info.get('dfg', []):
        if idx >= len(spans): continue
        a,z = spans[idx]; a,z = byte_to_char[a],byte_to_char[z]
        matches = [j+1 for j,(s,e) in enumerate(offsets) if e>s and s<z and e>a]
        if matches and len(nodes)<min(64,max_len-len(ids)-2):
            nodes.append((idx, matches, deps))
    tokens = [tokenizer.cls_token_id]+ids+[tokenizer.sep_token_id]
    n = len(tokens); end=n+len(nodes)
    pad = tokenizer.pad_token_id
    positions = list(range(pad+1,pad+1+n))+[0]*len(nodes)+[pad]*(max_len-end)
    input_ids = tokens+[tokenizer.unk_token_id]*len(nodes)+[pad]*(max_len-end)
    mask = np.zeros((max_len,max_len),dtype=bool)
    mask[:n,:n]=True
    mask[0,:end]=True; mask[n-1,:end]=True
    lookup={idx:n+i for i,(idx,_,_) in enumerate(nodes)}
    for i,(idx,links,deps) in enumerate(nodes):
        k=n+i; mask[k,k]=True
        mask[k,links]=True; mask[links,k]=True
        for dep in deps:
            if dep in lookup: mask[k,lookup[dep]]=True
    # Avoid completely masked padding rows (especially under mixed precision).
    for i in range(end,max_len): mask[i,i]=True
    return {'input_ids':torch.tensor(input_ids), 'attention_mask':torch.from_numpy(mask),
            'position_idx':torch.tensor(positions)}
