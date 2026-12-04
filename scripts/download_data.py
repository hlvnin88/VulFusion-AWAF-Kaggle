"""Fetch fixed sources and reuse local snapshots; never resample to target counts."""
import argparse, csv, hashlib, json, re, subprocess, sys, zipfile
from pathlib import Path
import gdown
from tqdm import tqdm
from datasets import load_dataset
from tree_sitter import Parser, Language

BIGVUL_ID = '1-0VhnHBp9IGh90s2wCNjeCMuy70HPl8X'
JULIET_URL = 'https://github.com/arichardson/juliet-test-suite-c.git'
NVD_REPO = 'arag0rn/SecVulEval'
NVD_REV = 'fbd4f1dc37c9a4653fad4ebd048e3f408602e444'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def language(path):
    ext = Path(str(path)).suffix
    if ext == '.c': return 'c'
    if ext in ('.C','.cpp','.cc','.cxx','.hpp','.hh','.hxx'): return 'cpp'
    return None

def bigvul(cache):
    p = cache/'bigvul.download'
    if not p.exists():
        tmp = cache/'bigvul.partial'
        if not gdown.download(id=BIGVUL_ID, output=str(tmp), quiet=False):
            raise RuntimeError('Big-Vul download failed')
        tmp.rename(p)
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            names = [n for n in z.namelist() if n.lower().endswith('.csv')]
            preferred = [n for n in names if Path(n).name.lower() == 'msr_data_cleaned.csv']
            if len(preferred or names) != 1: raise ValueError(f'Ambiguous Big-Vul CSV: {names}')
            with z.open((preferred or names)[0]) as f:
                import io
                yield from bigvul_csv(io.TextIOWrapper(f, encoding='utf-8-sig', errors='strict'))
    else:
        with p.open(encoding='utf-8-sig', newline='') as f: yield from bigvul_csv(f)

def bigvul_csv(f):
    csv.field_size_limit(sys.maxsize)
    reader = csv.DictReader(f)
    if not {'func_before','vul'} <= set(reader.fieldnames or []):
        raise ValueError('Expected Big-Vul CSV fields func_before and vul; inspect supplied Drive file')
    for r in tqdm(reader,desc='Big-Vul extraction'):
        if r['vul'] not in ('0','1') or not r['func_before']: continue
        lang = language(r.get('file_name') or r.get('file_path') or r.get('filepath') or '')
        if lang is None:
            raw = str(r.get('lang') or r.get('language') or '').lower()
            lang = {'c':'c','c++':'cpp','cpp':'cpp'}.get(raw,'cpp')
        yield {'code':r['func_before'],'label':int(r['vul']),'language':lang}

def walk(node):
    stack=[node]
    while stack:
        n=stack.pop(); yield n; stack.extend(reversed(n.children))

def juliet(cache, so):
    repo=cache/'juliet'
    if not repo.exists():
        subprocess.run(['git','clone',JULIET_URL,str(repo)],check=True)
    lock=cache/'juliet.commit'
    if lock.exists():
        subprocess.run(['git','-C',str(repo),'checkout','--detach',lock.read_text().strip()],check=True)
    else:
        lock.write_text(subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()+'\n')
    parsers={}
    for lang in ('c','cpp'):
        p=Parser(); p.set_language(Language(str(so),lang)); parsers[lang]=p
    for file in tqdm(sorted((repo/'testcases').rglob('*')),desc='Juliet extraction'):
        lang=language(file)
        if not file.is_file() or lang is None or file.suffix.lower() in ('.hpp','.hh','.hxx'): continue
        data=file.read_bytes(); tree=parsers[lang].parse(data)
        for node in walk(tree.root_node):
            if node.type!='function_definition': continue
            dec=node.child_by_field_name('declarator')
            if dec is None: continue
            fd=next((n for n in walk(dec) if n.type=='function_declarator'),None)
            if fd is None: continue
            name=fd.child_by_field_name('declarator')
            if name is None: continue
            name=data[name.start_byte:name.end_byte].decode('utf-8',errors='replace').split('::')[-1]
            # Restrict to explicit good/bad functions; helpers are not inferred.
            m=re.search(r'(?:^|_)(good|bad)$',name)
            if m is None: continue
            yield {'code':data[node.start_byte:node.end_byte].decode('utf-8',errors='replace'),'label':int(m[1]=='bad'),'language':lang}

def nvd():
    for r in tqdm(load_dataset(NVD_REPO,revision=NVD_REV,split='train'),desc='SecVulEval extraction'):
        lang=language(r['filepath'])
        if lang and isinstance(r['is_vulnerable'],bool) and r['func_body']:
            yield {'code':r['func_body'],'label':int(r['is_vulnerable']),'language':lang}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out_dir',default='data/raw'); p.add_argument('--cache',default='data/source_cache'); p.add_argument('--tree-sitter-so',default='build/my-languages.so'); a=p.parse_args()
    out=Path(a.out_dir); cache=Path(a.cache); out.mkdir(parents=True,exist_ok=True); cache.mkdir(parents=True,exist_ok=True)
    manifest=out/'sources.json'; info=json.loads(manifest.read_text()) if manifest.exists() else {}
    jobs={'juliet':lambda:juliet(cache,Path(a.tree_sitter_so).resolve()),'bigvul':lambda:bigvul(cache),'nvd':nvd}
    for name,job in jobs.items():
        dest=out/f'{name}.jsonl'
        if dest.exists():
            if name not in info or sha(dest)!=info[name]['sha256']: raise ValueError(f'Unverified or changed local snapshot: {dest}')
            print(f'[CACHE] {dest}'); continue
        tmp=out/f'{name}.partial'; count=0
        with tmp.open('w',encoding='utf-8') as f:
            for row in job(): f.write(json.dumps(row,ensure_ascii=False)+'\n'); count+=1
        if not count: raise ValueError(f'No samples from {name}')
        tmp.rename(dest)
        source={'juliet':JULIET_URL,'bigvul':BIGVUL_ID,'nvd':NVD_REPO}[name]
        revision={'juliet':lambda:(cache/'juliet.commit').read_text().strip(),'bigvul':lambda:sha(cache/'bigvul.download'),'nvd':lambda:NVD_REV}[name]()
        info[name]={'source':source,'revision':revision,'sha256':sha(dest),'rows':count}
        manifest.write_text(json.dumps(info,indent=2)+'\n'); print(f'[OK] {name}: {count}')
if __name__=='__main__': main()
