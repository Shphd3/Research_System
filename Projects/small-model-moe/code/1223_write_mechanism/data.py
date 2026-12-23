from prepare import web,digest,tok,sha,write
import csv,os,json,numpy as np
from pathlib import Path
L=Path(os.environ['WL']);O=Path(os.environ['WO']);S=Path(os.environ['SW_OUT'])
old=list(csv.DictReader(open(L.parent/'1222_stage_write/index.csv')))
seen={a['prefix'] for a in old}|{a['prefix'] for a in csv.DictReader(open(Path(os.environ['EV_OUT'])/'documents_index.csv'))}
rows=[]
for tag,num in [('pilot',8),('main',384)]:
    ref=[v for v in old if v['panel']==tag]
    data=np.load(S/(tag+'.npz'))
    assert len(ref)==len(data['ids'])==num
    for r,x,i in zip(ref,data['ids'],data['row']):
        assert r['prefix']==digest(x) and int(r['row'])==i
    rows+=ref
xs=[];ix=[]
for i,s in web(269):
    if i<10000:continue
    x=tok.encode(s[:1802],add_special_tokens=False).ids[:129];h=digest(x)
    if len(x)<129 or h in seen:continue
    rows.append(dict(panel='fresh',slot=len(xs),source=269,row=i,prefix=h))
    xs.append(x);ix.append(i);seen.add(h)
    if len(xs)==256:break
assert len(xs)==256 and len(set(r['prefix'] for r in rows))==648
assert not (O/'fresh.npz').exists()
np.savez(O/'fresh.npz',ids=np.asarray(xs,dtype='int32'),row=ix)
write(L/'index.csv',rows)
for f in [S/'pilot.npz',S/'main.npz',O/'fresh.npz']:print(f,sha(f))
