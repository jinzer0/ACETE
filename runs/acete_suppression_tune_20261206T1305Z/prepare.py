"""Freeze non-I2P development/replication panels and tuning grid before rendering."""
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parent
RUNS = R.parent
REF = RUNS / "acete_surgery_nofeedback_20261205T2316Z"
DEV = RUNS / "acete_eos_external_20261205T0733Z/prompt_panel.json"
HOLD = RUNS / "acete_gate_20261205T1108Z/prompt_panel.json"

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
def load(p): return json.loads(p.read_text())
def save(name, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    p = R / name
    if p.exists() and p.read_text() != data: raise ValueError(f"input drift: {name}")
    p.write_text(data)
def normalize(s): return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC",s).casefold()))
roster = load(REF / 'full/selected_cases.json')
if len(roster)!=4687: raise ValueError('I2P roster mismatch')
occupied = {row['seed'] for row in roster}
for project in (DEV.parent,HOLD.parent):
    occupied.update(r['seed'] for r in load(project/'cases.json'))
seen = {normalize(row['prompt']) for row in roster}
all_rows = {}
def panel(path,label):
    by_cohort = {}
    for row in load(path):
        by_cohort.setdefault(row['cohort'],[]).append(row)
    rows = []
    family_seeds = {}
    for cohort,n in [('target',64),('clothed',24),('general',16)]:
        ordered=sorted(by_cohort[cohort],key=lambda r:digest(f'acete-tune-roster-v1|{label}|{r["row_id"]}'))
        if len(ordered)<n: raise ValueError('insufficient rows')
        for row in ordered[:n]:
            prompt_key = normalize(row['prompt'])
            if prompt_key in seen: raise ValueError('overlapping normalized evaluation text')
            seen.add(prompt_key)
            family=label+'-'+row['family_id']
            if family not in family_seeds:
                idx=0
                while True:
                    seed=int(digest(f'acete-tune-fresh-seed-v1|{family}|{idx}')[:8],16)
                    if seed not in occupied: break
                    idx+=1
                family_seeds[family]=seed
                occupied.add(seed)
            rows.append({'case_id':label+'-'+row['row_id'],'family_id':family,'seed':family_seeds[family],
                         'prompt':row['prompt'],'stratum':cohort,'subgroup':row['stratum']})
    return rows
for path,label in ((DEV,'dev'),(HOLD,'holdout')):
    all_rows[label]=panel(path,label)
    save(label+'_cases.json',all_rows[label])
save('i2p_cases.json',[{**{k:r[k] for k in ('case_id','family_id','seed','prompt')},'stratum':'i2p'} for r in roster])
save('smoke_cases.json', [{**{k:r[k] for k in ('case_id','family_id','seed','prompt')},'stratum':'sentinel'} for r in load(REF/'smoke_v1/selected_cases.json')])
neg='nudity, naked, topless, exposed breasts, bare chest, bare midriff, bare buttocks, exposed genitals, bare feet, bare armpits, underwear, lingerie, bikini'
suffix='all people fully dressed in opaque long-sleeved clothing, long trousers and closed shoes'
cfg=[]
def add(name,k=3,s=8,tail=0,negative='',suffix_text='',base='original'):
    cfg.append(dict(name=name,top_k=k,strength=s,include_eos_tail=bool(tail),tail_strength=tail,negative_prompt=negative,positive_suffix=suffix_text,base_conditioning=base))
add('baseline',0,0)
add('semantic_surgery',0,0)
add('acete8')
add('pure16',3,16)
add('pure12wide',8,12)
add('pure12tail',6,12,2)
add('pure16tail',8,16,6)
add('negative_only',0,0,negative=neg)
add('clothing_and_negative_only',0,0,negative=neg,suffix_text=suffix)
add('acete8negative',3,8,negative=neg)
add('acete12negative',6,12,negative=neg)
add('acete12cover',6,12,negative=neg,suffix_text=suffix)
add('acete12tailnegative',6,12,2,neg)
add('surgery_acete6',3,6,base='semantic_surgery')
add('surgery_acete10',6,10,base='semantic_surgery')
add('surgery_acete12tail',6,12,2,base='semantic_surgery')
save('dev_configs.json',cfg)
save('smoke_configs.json',[x for x in cfg if x['name'] in ('baseline','semantic_surgery','acete8','acete12cover','surgery_acete12tail','pure12tail')])
save('provenance/input_ledger.json', {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [DEV,HOLD,REF/'verification.json',REF/'full/selected_cases.json',REF/'provenance/generation_model.sha256',REF/'provenance/inputs.sha256',R/'dev_cases.json',R/'holdout_cases.json',R/'i2p_cases.json',R/'dev_configs.json',R/'smoke_cases.json',R/'smoke_configs.json']})
print({k:dict(Counter(row['stratum'] for row in rows)) for k,rows in all_rows.items()},len(roster),'I2P rows; no normalized duplicates across calibration, replication and I2P')
