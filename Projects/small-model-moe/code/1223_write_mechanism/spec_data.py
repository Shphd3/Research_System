from prepare import web,digest,tok,sha,write
import csv,os,json,numpy as np
from pathlib import Path
L=Path(os.environ['WL']);O=Path(os.environ['WO']);S=Path(os.environ['SW_OUT'])
seen=set()
for f in [L.parent/'1222_stage_write/index.csv',L/'index.csv',Path(os.environ['EV_OUT'])/'documents_index.csv']:
    seen.update(a['prefix'] for a in csv.DictReader(open(f)))
rows=[];xs=[];ix=[]
for i,s in web(269):
    if i<15000:continue
    x=tok.encode(s[:1802],add_special_tokens=False).ids[:129];h=digest(x)
    if len(x)<129 or h in seen:continue
    rows.append(dict(panel='spectrum',slot=len(xs),source=269,row=i,prefix=h))
    xs.append(x);ix.append(i);seen.add(h)
    if len(xs)==512:break
assert len(xs)==512 and not (O/'spec.npz').exists()
np.savez(O/'spec.npz',ids=np.asarray(xs,dtype='int32'),row=ix)
write(L/'spectrum_index.csv',rows)
print(sha(O/'spec.npz'))
