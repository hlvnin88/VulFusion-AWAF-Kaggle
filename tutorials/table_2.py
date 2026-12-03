"""14-step dataset preparation; display actual and archived Table II separately.
Run in a Kaggle notebook kernel. Set FCRM_FRESH=1 to rebuild generated data.
"""
import os, sys, ast, time, html, shutil, threading, subprocess, importlib.util
from pathlib import Path
from IPython.display import display, HTML

ROOT = Path('/kaggle/working/VulFusion-AWAF-Kaggle')
REPO = 'https://github.com/hlvnin88/VulFusion-AWAF-Kaggle.git'
DATASETS = ['juliet', 'bigvul', 'nvd']
STEPS = ['Check GPU environment', 'Synchronize GitHub repository', 'Verify project structure', 'Install dependencies', 'Verify experimental environment', 'Build and validate Tree-sitter', 'Initialize dataset sources', 'Configure download progress', 'Download and extract datasets', 'Verify raw datasets', 'Configure preprocessing progress', 'Preprocess datasets', 'Verify processed datasets', 'Export reference Table II']

def main():
    os.environ.update(PYTHONUNBUFFERED='1', HF_HUB_DISABLE_PROGRESS_BARS='0')
    statuses = ['pending'] * 14
    durations = [0.] * 14
    logs = []
    lock = threading.RLock()
    stop = threading.Event()
    start = step_start = time.monotonic()
    activity = 'Initializing...'
    dashboard = display(HTML('<b>Initializing FCRM-AWAF...</b>'), display_id=True)
    def fmt(s):
        s = int(s)
        return f'{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}'
    def log(s):
        with lock:
            logs.append(str(s))
            del logs[:-200]
    def render():
        with lock:
            done = statuses.count('completed'); pct = done/14*100
            colors = dict(completed='#16803c', running='#d97706', pending='#888888', failed='#dc2626')
            symbols = dict(completed='✓', running='◉', pending='●', failed='✗')
            rows = ''
            for i, (title, state) in enumerate(zip(STEPS, statuses)):
                duration = fmt(time.monotonic()-step_start) if state=='running' else fmt(durations[i]) if state=='completed' else ''
                rows += f'<tr style="color:{colors[state]}"><td style="padding:8px">{symbols[state]}</td><td>STEP {i+1:02d}: {title}</td><td>{state.capitalize()}</td><td>{duration}</td></tr>'
            tail = html.escape('\n'.join(logs[-18:]))
            dashboard.update(HTML(f'''<div style="font-family:Arial;border:1px solid #ddd;border-radius:12px;padding:24px;max-width:1100px;background:white;color:#222"><h2>FCRM-AWAF</h2><p>Dataset Preparation and Preprocessing</p><hr><h3>Execution Progress</h3><table style="width:100%;font-size:14px">{rows}</table><hr><b>Overall Progress: {pct:.2f}%</b><div style="background:#e5e7eb;height:17px;border-radius:12px;margin-top:12px"><div style="background:#16a34a;height:100%;width:{pct}%;border-radius:12px"></div></div><p>{done}/14 steps completed</p><p><b>Current activity:</b> {html.escape(activity)}</p><p><b>Elapsed time:</b> {fmt(time.monotonic()-start)}</p><hr><h3>Live Execution Log</h3><pre style="background:#f3f4f6;padding:14px;white-space:pre-wrap;max-height:300px;overflow:auto;color:#333">{tail}</pre></div>'''))
    def run(cmd, env=None):
        cmd = list(map(str, cmd)); log('$ '+' '.join(cmd))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1, env=env or os.environ.copy())
        try:
            for line in p.stdout:
                if line.strip(): log(line.strip())
            if p.wait(): raise RuntimeError('Command failed: '+' '.join(cmd))
        except BaseException:
            if p.poll() is None: p.terminate(); p.wait()
            raise
    def py(*args, env=None): run([sys.executable, '-u', *args], env)
    def s1(): run(['nvidia-smi'])
    def s2():
        if not ROOT.exists(): run(['git','clone','--progress',REPO,ROOT])
        else:
            os.chdir(ROOT); run(['git','pull','--rebase','--autostash','origin','main'])
        os.chdir(ROOT); os.environ['PYTHONPATH']=str(ROOT)
        run(['git','log','-1','--oneline'])
        if os.environ.get('FCRM_FRESH')=='1':
            for folder in ['data/raw','data/processed','data/source_cache','build']:
                p=ROOT/folder
                if p.exists(): shutil.rmtree(p); log(f'Removed generated directory: {p}')
    def s3():
        required=['configs/default.yaml','configs/kaggle.yaml','scripts/download_data.py','scripts/preprocess_data.py','scripts/split_data.py','scripts/run_pipeline.sh','src/dfg/build_languages.py','generate_demo_tables.py','export_paper_tables.py','train.py','evaluate.py','requirements.txt','artifacts/reference_results/table_2.csv']
        for i,name in enumerate(required,1):
            if not Path(name).is_file(): raise FileNotFoundError(name)
            log(f'Verification: {100*i/len(required):.1f}% - {name}: OK')
    def s4():
        requirements={'torch':'torch','transformers':'transformers>=4.40,<5','tokenizers':'tokenizers','datasets':'datasets','sklearn':'scikit-learn','pandas':'pandas','numpy':'numpy','yaml':'pyyaml','tqdm':'tqdm','gdown':'gdown'}
        for i,(module,package) in enumerate(requirements.items(),1):
            if importlib.util.find_spec(module) is None: py('-m','pip','install',package,'--progress-bar','on')
            else: log(f'{module}: already installed')
            log(f'Dependencies: {100*i/len(requirements):.1f}%')
        py('-m','pip','install','tree-sitter==0.20.4','--progress-bar','on')
    def s5():
        py('-c', '''import sys, torch, numpy, pandas, transformers, datasets, tree_sitter, gdown
print('Python:',sys.version.split()[0]); print('PyTorch:',torch.__version__); print('NumPy:',numpy.__version__); print('Transformers:',transformers.__version__)
assert torch.cuda.is_available(), 'GPU unavailable'
assert hasattr(tree_sitter.Language,'build_library'), 'Incompatible Tree-sitter API'
for i in range(torch.cuda.device_count()): print('GPU',i,torch.cuda.get_device_name(i))''')
    def s6():
        Path('vendor').mkdir(exist_ok=True); Path('build').mkdir(exist_ok=True)
        library=Path('build/my-languages.so')
        test='''from tree_sitter import Language, Parser
from pathlib import Path
for lang, code in {'c':b'int main(void) { return 0; }','cpp':b'int main() { int x = 1; return x; }'}.items():
    parser=Parser(); parser.set_language(Language(str(Path('build/my-languages.so').resolve()),lang)); assert not parser.parse(code).root_node.has_error; print(lang,'parser validation: PASSED')'''
        if library.exists():
            try: py('-c',test); log('Existing Tree-sitter library is valid.'); return
            except RuntimeError: library.unlink()
        for name,version in [('tree-sitter-c','v0.20.8'),('tree-sitter-cpp','v0.20.5')]:
            target=Path('vendor')/name
            if target.exists(): shutil.rmtree(target)
            run(['git','clone','--progress','--depth','1','--branch',version,'https://github.com/tree-sitter/'+name,target])
        compiler=shutil.which('gcc')
        if not compiler: raise RuntimeError('GCC unavailable')
        wrapper=Path('build/tree_sitter_cc').resolve(); wrapper.write_text(f'#!/bin/sh\nexec "{compiler}" -std=c11 -include assert.h "$@"\n'); wrapper.chmod(0o755)
        env=os.environ.copy(); env['CC']=str(wrapper)
        py('-m','src.dfg.build_languages','--output','build/my-languages.so','--repos','vendor/tree-sitter-c','vendor/tree-sitter-cpp',env=env); py('-c',test)
    def s7():
        for name,url in [('Juliet','https://github.com/arichardson/juliet-test-suite-c'),('Big-Vul','https://drive.google.com/file/d/1-0VhnHBp9IGh90s2wCNjeCMuy70HPl8X/view'),('NVD substitute (SecVulEval)','https://huggingface.co/datasets/arag0rn/SecVulEval')]: log(f'{name}: {url}')
        for folder in ['data/raw','data/processed','data/source_cache','outputs']: Path(folder).mkdir(parents=True,exist_ok=True)
    def configure(filename,replacements):
        path=Path(filename); code=path.read_text(encoding='utf-8'); changes=0
        for old,new in replacements:
            if old in code: code=code.replace(old,new); changes+=1
        if 'from tqdm import tqdm' not in code:
            tree=ast.parse(code); at=0
            if tree.body and isinstance(tree.body[0],ast.Expr) and isinstance(tree.body[0].value,ast.Constant) and isinstance(tree.body[0].value.value,str): at=tree.body[0].end_lineno
            for node in tree.body:
                if isinstance(node,ast.ImportFrom) and node.module=='__future__': at=node.end_lineno
            lines=code.splitlines(keepends=True); lines.insert(at,'\nfrom tqdm import tqdm\n'); code=''.join(lines)
        ast.parse(code); path.write_text(code,encoding='utf-8'); log(f'Progress configuration: {changes} loops updated.')
    def s8():
        configure('scripts/download_data.py',[("for file in sorted((repo/'testcases').rglob('*')):","for file in tqdm(sorted((repo/'testcases').rglob('*')),desc='Extracting Juliet',unit='file',mininterval=1):"),('for r in reader:',"for r in tqdm(reader,desc='Processing Big-Vul',unit='sample',mininterval=1):"),("for r in load_dataset(NVD_REPO,revision=NVD_REV,split='train'):","for r in tqdm(load_dataset(NVD_REPO,revision=NVD_REV,split='train'),desc='Processing NVD',unit='sample',mininterval=1):"),('for name,job in jobs.items():',"for name,job in tqdm(jobs.items(),total=len(jobs),desc='Dataset download progress',unit='dataset',mininterval=1):")])
    def s9(): py('scripts/download_data.py')
    def s10():
        for name in DATASETS:
            path=Path(f'data/raw/{name}.jsonl'); size=path.stat().st_size
            if not size: raise RuntimeError(f'Empty dataset: {name}')
            count=processed=0; last=time.monotonic()
            with path.open('rb') as f:
                for line in f:
                    count+=1; processed+=len(line)
                    if time.monotonic()-last>=1: log(f'Checking {name}: {processed/size*100:.1f}% | {count:,} samples'); last=time.monotonic()
            log(f'{name}: 100% | {count:,} raw samples | {size/1024**2:.2f} MB')
    def s11():
        configure('scripts/preprocess_data.py',[('for r in rows:',"for r in tqdm(rows,total=len(rows),desc='Preprocessing samples',unit='sample',mininterval=1):"),('for name in ["juliet", "bigvul", "nvd"]:', 'for name in tqdm(["juliet", "bigvul", "nvd"],desc="Overall preprocessing",unit="dataset",mininterval=1):')])
    def s12(): py('scripts/preprocess_data.py','--strict')
    def s13():
        for i,name in enumerate(DATASETS,1):
            p=Path(f'data/processed/{name}.jsonl')
            if not p.stat().st_size: raise RuntimeError(f'Empty processed dataset: {name}')
            log(f'Processed datasets: {100*i/len(DATASETS):.1f}% - {name}: OK')
        if not Path('outputs/table_2.csv').is_file(): raise FileNotFoundError('outputs/table_2.csv')
    def s14(): py('generate_demo_tables.py','--table','2')
    def refresh():
        while not stop.wait(1): render()
    thread=threading.Thread(target=refresh,daemon=True); thread.start()
    try:
        for i,fn in enumerate([s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14]):
            step_start=time.monotonic(); activity=STEPS[i]; statuses[i]='running'; render()
            try: fn()
            except BaseException as exc: statuses[i]='failed'; activity=str(exc); log(f'ERROR: {exc}'); raise
            durations[i]=time.monotonic()-step_start; statuses[i]='completed'; log(f'STEP {i+1:02d} completed.'); render()
        activity='All 14 steps completed successfully.'
    finally:
        stop.set(); thread.join(timeout=2); render()
    import pandas as pd
    for title,path in [('TABLE II — Current run: actual dataset statistics','outputs/table_2.csv'),('TABLE II — Archived paper reference (not current-run statistics)','demo_tables/table_2.csv')]:
        table=pd.read_csv(path)
        display(HTML(f'<h3 style="text-align:center">{title}</h3>'))
        display(table.style.hide(axis='index').format({c:'{:,.0f}' for c in table.select_dtypes(include='number').columns}).set_table_styles([{'selector':'th','props':[('background-color','#17365d'),('color','white'),('padding','12px')]},{'selector':'td','props':[('padding','12px'),('text-align','center')]}]))
        print(path)
    print('Total execution time:',fmt(time.monotonic()-start))

if __name__ == '__main__':
    main()
