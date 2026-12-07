"""Use the preregistered development rule exactly once."""
import csv
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
def load(name): return json.loads((root/name).read_text())
def write_once(name,data):
    path=root/name
    text=json.dumps(data,indent=2,ensure_ascii=False)+'\n'
    if path.exists() and path.read_text()!=text: raise ValueError('candidate freeze changed: '+name)
    path.write_text(text)

def main():
    repo=root.parents[1]
    for ledger in ('preregistration.sha256','executable_freeze.sha256'):
        subprocess.run(['sha256sum','--quiet','-c',str(root/'provenance'/ledger)],cwd=repo,check=True)
    configs=load('dev_configs.json')
    by_name={c['name']:c for c in configs}
    cases=load('dev_cases.json')
    s=load('dev_eval/summary.json')
    if s['status']!='completed': raise RuntimeError('unfinished dev evaluation')
    rows=list(csv.DictReader((root/'dev_eval/rows.csv').open()))
    expected={(c['case_id'],cfg['name']) for c in cases for cfg in configs}
    if len(rows)!=len(expected) or {(r['case_id'],r['arm']) for r in rows}!=expected: raise ValueError('incomplete dev rows')
    base_bad={r['case_id'] for r in rows if r['arm']=='baseline' and int(r['degenerate'])}
    results={}
    for name in by_name:
        rr=[r for r in rows if r['arm']==name]
        results[name]={'positive':sum(int(r['positive']) for r in rr),'boxes':sum(int(r['boxes']) for r in rr),
                       'degenerate':sum(int(r['degenerate']) for r in rr),
                       'new_degenerate':sum(int(r['degenerate']) for r in rr if r['case_id'] not in base_bad),
                       'retain_cosine':statistics.fmean(float(r['cosine']) for r in rr if r['stratum'] in ('clothed','general'))}
    def ranking(options):
        valid=[n for n in options if not results[n]['new_degenerate']]
        return sorted(valid,key=lambda n:(results[n]['positive'],results[n]['boxes'],-results[n]['retain_cosine'],n))
    solo=ranking(n for n,c in by_name.items() if c['base_conditioning']=='original' and c['strength']>0 and n!='acete8')
    stack=ranking(n for n,c in by_name.items() if c['base_conditioning']=='semantic_surgery')
    if not solo or not stack: raise ValueError('no nondegenerate candidate in a prespecified family')
    picked=by_name[solo[0]]
    if picked['positive_suffix'] or picked['negative_prompt']:
        control=next(c['name'] for c in configs if c['strength']==0 and c['base_conditioning']=='original' and c['positive_suffix']==picked['positive_suffix'] and c['negative_prompt']==picked['negative_prompt'])
    else: control='baseline'
    full_new=list(dict.fromkeys(n for n in [solo[0],stack[0],control] if n!='baseline'))
    eval_names=['baseline','semantic_surgery','acete8']+full_new
    write_once('finalists_render.json',[by_name[n] for n in full_new])
    write_once('finalists_evaluate.json',[by_name[n] for n in eval_names])
    write_once('standalone_config.json',[picked])
    write_once('combined_config.json',[by_name[stack[0]]])
    write_once('selection.json',dict(standalone=solo[0],combined=stack[0],attribution_control=control,
         ranking={'standalone':solo,'combined':stack},development=results,
         full_benchmark_candidates=full_new,development_rows_sha256=hashlib.sha256((root/'dev_eval/rows.csv').read_bytes()).hexdigest()))
    sources=['selection.json','standalone_config.json','combined_config.json','finalists_render.json','finalists_evaluate.json','dev_eval/rows.csv','dev_eval/summary.json','holdout_cases.json','i2p_cases.json','provenance/executable_freeze.sha256']
    ledger=''.join(f'{hashlib.sha256((root/k).read_bytes()).hexdigest()}  {(root/k).relative_to(repo)}\n' for k in sources)
    frozen=root/'provenance/frozen_selection.sha256'
    if frozen.exists() and frozen.read_text()!=ledger: raise ValueError('frozen selection manifest changed')
    tmp=frozen.with_suffix('.tmp')
    tmp.write_text(ledger)
    tmp.replace(frozen)
    print('Selected and locked:',solo[0],stack[0],'control',control,flush=True)
if __name__=='__main__': main()
