from pathlib import Path
import json,hashlib,sys
from PIL import Image, ImageChops
r=Path(__file__).resolve().parent
orig=r.parent/'acete_surgery_nofeedback_20261205T2316Z/smoke_v1'
old=next((orig/'cases').glob('*/records.json'))
stage=sys.argv[1] if len(sys.argv)>1 else 'smoke'
out={}
for arm in ('baseline','acete8','semantic_surgery'):
    a=next(x for x in json.loads(old.read_text())['records'] if x['arm']==arm)
    p=orig/a['image']
    if hashlib.sha256(p.read_bytes()).hexdigest()!=a['image_sha256']: raise ValueError('archived smoke hash')
    new=r/stage/'cases'/old.parent.name/(arm+'.png')
    with Image.open(p) as left, Image.open(new) as right:
        if ImageChops.difference(left.convert('RGB'),right.convert('RGB')).getbbox(): raise ValueError('pixel mismatch '+arm)
    out[arm]={'pixel_identical':True,'new_sha256':hashlib.sha256(new.read_bytes()).hexdigest(),'previous_sha256':a['image_sha256']}
(r/(stage+'_parity.json')).write_text(json.dumps(out,indent=2)+'\n')
print('Sentinel matched previous three arms pixel for pixel')
