"""14-step dataset preparation; display archived original-study Table II separately from measured statistics.
Run in a Kaggle notebook kernel. Set FCRM_FRESH=1 to rebuild generated data.
"""
import os, sys, ast, time, html, shutil, threading, subprocess, importlib.util, json, re, statistics
from datetime import datetime, timedelta
from pathlib import Path
from IPython.display import display, HTML

ROOT = Path(__file__).resolve().parents[1]
REPO = 'https://github.com/hlvnin88/VulFusion-AWAF-Kaggle.git'
DATASETS = ['juliet', 'bigvul', 'nvd']
STEPS = ['Check GPU environment', 'Verify repository version', 'Verify project structure', 'Install dependencies', 'Verify experimental environment', 'Build and validate Tree-sitter', 'Initialize dataset sources', 'Verify download configuration', 'Download and extract datasets', 'Verify raw datasets', 'Verify preprocessing configuration', 'Preprocess datasets', 'Verify processed datasets', 'Verify statistics and load original-study Table II']

def main():
    os.environ.update(PYTHONUNBUFFERED='1', HF_HUB_DISABLE_PROGRESS_BARS='0')
    history_path = ROOT / 'outputs' / 'table_2_timing.json'
    fresh = os.environ.get('FCRM_FRESH') == '1'
    mode = 'fresh' if fresh else 'cached'
    try:
        timing_history = json.loads(history_path.read_text(encoding='utf-8'))
        if not isinstance(timing_history, dict):
            timing_history = {}
    except (OSError, ValueError):
        timing_history = {}
    samples = [r for r in timing_history.get(mode, [])
               if isinstance(r, list) and len(r) == len(STEPS)
               and all(isinstance(v, (int, float)) and 0 <= v < 1e7 for v in r)]
    estimates = [statistics.median(r[i] for r in samples) if samples else None
                 for i in range(len(STEPS))]
    subtask = {'name': None, 'eta': None, 'updated': None}
    statuses = ['pending'] * 14
    durations = [0.] * 14
    logs = []
    lock = threading.RLock()
    stop = threading.Event()
    start = step_start = time.monotonic()
    activity = 'Initializing...'
    dashboard = display(HTML('<b>Initializing FCRM-AWAF...</b>'), display_id=True)
    def fmt(s):
        if s is None: return "Estimating..."
        s = max(0, int(s))
        return f'{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}'
    def log(s):
        with lock:
            logs.append(str(s))
            del logs[:-200]
            # tqdm reports remaining time for its own loop, not the whole step.
            m = re.search(r'^(.*?)\s*:\s*\d+%.*?\[([\d:]+)<([\d:]+),', str(s))
            if m:
                seconds = 0
                for part in m.group(3).split(':'):
                    seconds = seconds * 60 + int(part)
                subtask.update(name=m.group(1), eta=seconds, updated=time.monotonic())
    def render():
        with lock:
            done = statuses.count('completed'); pct = done/14*100
            colors = dict(completed='#16803c', running='#d97706', pending='#888888', failed='#dc2626')
            symbols = dict(completed='✓', running='◉', pending='●', failed='✗')
            rows = ''
            now = time.monotonic()
            remaining = []
            for i, (title, state) in enumerate(zip(STEPS, statuses)):
                duration = fmt(time.monotonic()-step_start) if state=='running' else fmt(durations[i]) if state=='completed' else ''
                eta = None
                if state == 'completed': eta = 0
                elif state == 'running' and estimates[i] is not None:
                    # If the historical estimate is exceeded, avoid a false zero ETA.
                    left = estimates[i] - (now - step_start)
                    eta = left if left > 0 else None
                elif state == 'pending': eta = estimates[i]
                remaining.append(eta)
                rows += f'<tr style="color:{colors[state]}"><td style="padding:8px">{symbols[state]}</td><td>STEP {i+1:02d}: {title}</td><td>{state.capitalize()}</td><td>{duration or "—"}</td><td>{fmt(eta)}</td></tr>'
            overall = sum(remaining) if all(x is not None for x in remaining) else None
            if 'failed' in statuses: overall = None
            elapsed = now - start
            finish = (datetime.now().astimezone() + timedelta(seconds=overall)).strftime('%H:%M:%S %Z') if overall is not None else 'Estimating...'
            sub_eta = subtask['eta']
            if sub_eta is not None:
                sub_eta = max(0, sub_eta - (now - subtask['updated']))
            sub_html = (f"<p><b>Active subtask:</b> {html.escape(subtask['name'])} | Remaining: {fmt(sub_eta)}</p>" if subtask['name'] and 'running' in statuses else '')
            tail = html.escape('\n'.join(logs[-18:]))
            dashboard.update(HTML(f'''<div style="font-family:Arial;border:1px solid #ddd;border-radius:12px;padding:24px;max-width:1100px;background:white;color:#222"><h2>FCRM-AWAF</h2><p>Dataset Preparation and Preprocessing</p><hr><h3>Execution Progress</h3><table style="width:100%;font-size:14px"><tr><th></th><th>Execution step</th><th>Status</th><th>Elapsed</th><th>Remaining (history)</th></tr>{rows}</table><hr><b>Overall Progress: {pct:.2f}%</b><div style="background:#e5e7eb;height:17px;border-radius:12px;margin-top:12px"><div style="background:#16a34a;height:100%;width:{pct}%;border-radius:12px"></div></div><p>{done}/14 steps completed</p><p><b>Current activity:</b> {html.escape(activity)}</p><p><b>Elapsed time:</b> {fmt(time.monotonic()-start)}</p><p><b>Estimated remaining:</b> {fmt(overall)} | <b>Estimated total:</b> {fmt(elapsed+overall if overall is not None else None)}</p><p><b>Estimated finish (kernel timezone):</b> {finish}</p><p>ETA basis: {len(samples)} previous {mode} runs. Unknown or exceeded estimates remain unestimated.</p>{sub_html}<hr><h3>Live Execution Log</h3><pre style="background:#f3f4f6;padding:14px;white-space:pre-wrap;max-height:300px;overflow:auto;color:#333">{tail}</pre></div>'''))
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
        os.chdir(ROOT); os.environ['PYTHONPATH']=str(ROOT)
        run(['git','log','-1','--oneline'])
        if os.environ.get('FCRM_FRESH')=='1':
            for folder in ['data/raw','data/processed','data/source_cache','data/splits','data/input_cache','build']:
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
    def s8():
        ast.parse(Path('scripts/download_data.py').read_text()); log('Download source syntax verified.')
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
        ast.parse(Path('scripts/preprocess_data.py').read_text()); log('Preprocessing source syntax verified.')
    def s12(): py('scripts/preprocess_data.py','--strict')
    def s13():
        for i,name in enumerate(DATASETS,1):
            p=Path(f'data/processed/{name}.jsonl')
            if not p.stat().st_size: raise RuntimeError(f'Empty processed dataset: {name}')
            log(f'Processed datasets: {100*i/len(DATASETS):.1f}% - {name}: OK')
        if not Path('outputs/table_2.csv').is_file(): raise FileNotFoundError('outputs/table_2.csv')
    def s14():
        import pandas as pd
        t=pd.read_csv('outputs/table_2.csv'); assert len(t)==3 and (t['Vulnerable']+t['Non-vulnerable']==t['Total Samples']).all()
        log('Measured statistics verified: outputs/table_2.csv')
        reference = pd.read_csv(ROOT / 'artifacts/reference_results/table_2.csv')
        if len(reference) != 3 or not (reference['Vulnerable'] + reference['Non-vulnerable'] == reference['Total Samples']).all():
            raise ValueError('Invalid original-study Table II')
        log('Original-study Table II loaded from archived paper data, not current-run measurements.')
    def refresh():
        while not stop.wait(1): render()
    thread=threading.Thread(target=refresh,daemon=True); thread.start()
    try:
        for i,fn in enumerate([s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14]):
            step_start=time.monotonic(); activity=STEPS[i]; statuses[i]='running'; subtask.update(name=None, eta=None, updated=None); render()
            try: fn()
            except BaseException as exc: statuses[i]='failed'; activity=str(exc); log(f'ERROR: {exc}'); raise
            durations[i]=time.monotonic()-step_start; statuses[i]='completed'; log(f'STEP {i+1:02d} completed.'); render()
        activity='All 14 steps completed successfully.'
        history_path.parent.mkdir(parents=True, exist_ok=True)
        timing_history[mode] = (samples + [durations.copy()])[-10:]
        tmp = history_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(timing_history, indent=2), encoding='utf-8')
        tmp.replace(history_path)
    finally:
        stop.set(); thread.join(timeout=2); render()
    import pandas as pd
    for title,path in [('TABLE II — BENCHMARK DATASETS USED IN THIS STUDY', ROOT / 'artifacts/reference_results/table_2.csv')]:
        table=pd.read_csv(path)
        display(HTML(f'<h3 style="text-align:center">{title}</h3>'))
        display(table.style.hide(axis='index').format({c:'{:,.0f}' for c in table.select_dtypes(include='number').columns}).set_table_styles([{'selector':'th','props':[('background-color','#17365d'),('color','white'),('padding','12px')]},{'selector':'td','props':[('padding','12px'),('text-align','center')]}]))
    print('Total execution time:',fmt(time.monotonic()-start))

if __name__ == '__main__':
    main()
