"""Notebook monitor driven by measured work, never by synthetic progress."""
import html, json, os, subprocess, sys, threading, time
from pathlib import Path
from collections import deque
from IPython.display import display, HTML

ROOT=Path(__file__).resolve().parents[1]

def fmt(x):
    if x is None: return 'Estimating...'
    x=max(0,int(x)); return f'{x//3600:02d}:{x%3600//60:02d}:{x%60:02d}'

class Monitor:
    def __init__(self, title, jobs, log):
        self.title=title; self.jobs=jobs; self.log=Path(log); self.log.parent.mkdir(parents=True,exist_ok=True)
        self.start=time.monotonic(); self.states={j:{'status':'Pending','elapsed':None,'eta':None} for j in jobs}; self.current=None
        self.phase='Preparing'; self.phase_start=self.start; self.event={}; self.history=[]; self.tail=deque(maxlen=15); self.stop=threading.Event(); self.lock=threading.RLock(); self.rates={}; self.work={}; self.rows=[]; self.phase_rows=[]; self.epoch=1; self.epochs=20; self.phase_estimates={}; self.gpu='Unavailable'; self.failed=False; self.components={}; self.component_current=None
        self.handle=display(HTML('Initializing...'),display_id=True); self.thread=threading.Thread(target=self.refresh,daemon=True); self.thread.start()
    def refresh(self):
        tick=0
        while not self.stop.wait(1):
            if tick%5==0:
                try:
                    self.gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True,timeout=3).strip()
                except Exception: self.gpu='Unavailable'
            tick+=1; self.render()
    def set_work(self, work): self.work=work
    def estimate(self, job):
        if self.states[job]['status']=='Completed': return 0
        if job not in self.work: return None
        w=self.work[job]
        if w.get('Training',0)==0 and w.get('Validation',0)==0:
            rate=self.rates.get('Testing')
            n=self.event.get('completed',0) if job==self.current and self.phase=='Testing' else 0
            return max(0,w['Testing']-n)/rate if rate else None
        if 'Training' not in self.rates: return None
        rates={**self.rates}; rates.setdefault('Validation',rates['Training']); rates.setdefault('Testing',rates['Validation'])
        if job==self.current:
            ep=max(1,self.epoch); phase=self.phase; n=self.event.get('completed',0)
            tr=w['Training']*max(0,self.epochs-ep+1); va=w['Validation']*max(0,self.epochs-ep+1); te=w['Testing']
            if phase=='Training': tr-=n
            elif phase=='Validation': tr-=w['Training']; va-=n
            elif phase=='Testing': tr=va=0; te-=n
            elif phase in ('Training complete','Load best checkpoint'): tr=va=0
            return sum(max(0,v)/rates[k] for k,v in [('Training',tr),('Validation',va),('Testing',te)])
        return sum(w[k]*self.epochs/rates[k] for k in ('Training','Validation'))+w['Testing']/rates['Testing']
    def consume(self,line):
        with self.lock:
            with self.log.open('a',encoding='utf-8') as f: f.write(line+'\n')
            if not line.startswith('[FCRM_PROGRESS]'): self.tail.append(line); return
            e=json.loads(line[len('[FCRM_PROGRESS]'):]); kind=e['event']
            if kind=='phase_start':
                self.phase=e['phase']; self.phase_start=time.monotonic(); self.event=e
            elif kind=='phase_progress':
                self.event=e
                if e.get('speed',0)>0:
                    self.phase_estimates[self.phase]=e['total']/e['speed']
                    if self.phase in ('Training','Validation','Testing'): self.rates[self.phase]=e['speed']
            elif kind=='component_start':
                self.component_current=e['name']
            elif kind=='component_end':
                self.components[e['name']]=e['elapsed']; self.component_current=None
            elif kind=='phase_end':
                self.phase_rows.append((self.phase, e.get('elapsed'),0)); self.event={**self.event,**e}
            elif kind=='epoch_start': self.epoch=e['epoch']; self.epochs=e['max_epochs']
            elif kind=='epoch_end': self.history.append(e)
            elif kind=='training_start': self.epochs=e['max_epochs']
            elif kind=='training_end': self.phase='Training complete'; self.event={}
            elif kind=='stage': self.phase=e['name']; self.phase_start=time.monotonic(); self.event={'eta':self.phase_estimates.get(self.phase)}
            elif kind=='stage_end':
                self.phase_estimates[e['name']]=e['elapsed']; self.phase_rows.append((e['name'],e['elapsed'],0)); self.event={'percentage':100,'eta':0}
            elif kind=='checkpoint_loading': self.phase='Load best checkpoint'; self.phase_start=time.monotonic(); self.event={}
            elif kind=='result': self.rows.append(e)
            elif kind.startswith('checkpoint'): self.tail.append(kind+' '+str(e.get('epoch','')))
    def run(self, job, command):
        self.job_start=time.monotonic(); self.current=job; self.states[job]['status']='Running'; self.phase='Initializing'; self.phase_start=self.job_start; self.event={}; self.history=[]; self.phase_rows=[]; self.epoch=1; self.components={}; self.component_current=None
        env=os.environ.copy(); env.update(PYTHONPATH=str(ROOT),PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false')
        p=subprocess.Popen([str(x) for x in command],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1)
        try:
            for line in p.stdout:
                if line.strip(): self.consume(line.strip())
            if p.wait(): raise RuntimeError(f'{job} failed; see {self.log}')
            self.states[job]['status']='Completed'
        except BaseException:
            self.states[job]['status']='Failed'; self.failed=True
            if p.poll() is None: p.terminate(); p.wait()
            raise
        finally:
            self.states[job]['elapsed']=time.monotonic()-self.job_start; self.current=None; self.render()
    def render(self):
        with self.lock:
            elapsed=time.monotonic()-self.start; done=sum(v['status']=='Completed' for v in self.states.values())
            estimates=[self.estimate(j) for j in self.jobs]; compute=[self.estimate(j) for j in self.work]; remaining=sum(compute) if compute and all(x is not None for x in compute) else (0 if done==len(self.jobs) else None)
            esc=lambda x:html.escape(str(x)); rows=''
            for j,eta in zip(self.jobs,estimates):
                s=self.states[j]; t=time.monotonic()-self.job_start if j==self.current else s['elapsed']; rows+=f'<tr><td>{esc(j)}</td><td>{s["status"]}</td><td>{fmt(t) if t is not None else "—"}</td><td>{fmt(eta)}</td></tr>'
            e=self.event; pct=e.get('percentage',0); phase_eta=e.get('eta');
            if phase_eta is not None and phase_eta>0: phase_eta=max(0,phase_eta-(time.monotonic()-self.phase_start-e.get('elapsed',0)))
            batch=f'{e.get("completed","—")}/{e.get("total","—")}'
            hist=''.join(f'<tr><td>{x["epoch"]}</td><td>{x["train_loss"]:.4f}</td><td>{x["validation_loss"]:.4f}</td><td>{x["validation_f1"]:.4f}</td><td>{fmt(x["duration"])}</td></tr>' for x in self.history)
            phases=''.join(f'<tr><td>{esc(n)}</td><td>{fmt(t)}</td><td>{fmt(a)}</td></tr>' for n,t,a in self.phase_rows[-12:])
            components=''.join(f'<tr><td>{esc(k)}</td><td>{v:.3f} s</td></tr>' for k,v in self.components.items())
            metrics=['accuracy','precision','recall','f1','roc_auc','mcc']; result=''.join('<tr><td>'+esc(r['dataset'])+'</td><td>'+esc(r['model'])+'</td>'+''.join(f'<td>{r[k]:.4f}</td>' for k in metrics)+'</tr>' for r in self.rows)
            self.handle.update(HTML(f'''<div style="font-family:Arial;padding:20px;border:1px solid #ccc;color:#222;background:white"><style>table.monitor{{width:100%;border-collapse:collapse}}.monitor td,.monitor th{{padding:6px;border-bottom:1px solid #ddd;text-align:left}}.monitor th{{background:#17365d;color:white}}</style><h2>{esc(self.title)}</h2><p>Elapsed: <b>{fmt(elapsed)}</b> | Remaining (maximum epoch plan, compute only): <b>{fmt(remaining)}</b> | Estimated total: {fmt(elapsed+remaining if remaining is not None else None)}</p><p>Completed jobs: {done}/{len(self.jobs)} (not time-weighted)</p><progress value="{done}" max="{len(self.jobs)}" style="width:100%"></progress><table class="monitor"><tr><th>Job</th><th>Status</th><th>Elapsed</th><th>Compute ETA</th></tr>{rows}</table><h3>{esc(self.current or 'No active job')} — {esc(self.phase)}</h3><p>Epoch: {self.epoch}/{self.epochs} | Batch / item: {batch} | Speed: {e.get('speed',0):.2f}/s | Loss: {e.get('loss','—')}</p><p>Step elapsed: {fmt(time.monotonic()-self.phase_start)} | Step ETA: {fmt(phase_eta)} | {pct:.1f}%</p><progress value="{pct}" max="100" style="width:100%"></progress><h4>Completed subphases</h4><table class="monitor"><tr><th>Phase</th><th>Elapsed</th><th>Remaining</th></tr>{phases}</table><h4>Sampled first-batch operations (primary device)</h4><p>Active operation: {esc(self.component_current or "—")}</p><table class="monitor"><tr><th>Operation</th><th>Measured duration</th></tr>{components}</table><h4>Epoch history</h4><table class="monitor"><tr><th>Epoch</th><th>Train loss</th><th>Val loss</th><th>Val F1</th><th>Time</th></tr>{hist}</table><h4>Measured test results</h4><table class="monitor"><tr><th>Dataset</th><th>Model</th>{''.join('<th>'+k+'</th>' for k in metrics)}</tr>{result}</table><h4>GPU utilization / memory</h4><pre>{esc(self.gpu)}</pre><h4>Live log</h4><pre style="white-space:pre-wrap;max-height:250px;overflow:auto;background:#f2f2f2">{esc(chr(10).join(self.tail))}</pre></div>'''))
    def close(self): self.stop.set(); self.thread.join(timeout=2); self.render()

def show_table(path,title):
    import pandas as pd
    display(HTML('<h3>'+html.escape(title)+'</h3>'))
    display(pd.read_csv(path).style.hide(axis='index').format(precision=4,na_rep='—'))
