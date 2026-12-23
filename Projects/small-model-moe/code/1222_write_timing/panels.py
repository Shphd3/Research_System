from prepare import web,digest,sha,tok,paths,write,out,log
import csv,numpy as np,os
from pathlib import Path
O=Path(os.environ['TW_OUT']);L=Path(os.environ['TW_LOG'])
seen=set()
for z in ['1221_loopstudy','1221_read8v7']:
    for a in (out.parent/z).glob('data_*.npz'):
        seen.update(digest(v) for v in np.load(a)['ids'])
for x in np.load(out.parent/'1221_loopstudy/matched.npz')['ids']:
    seen.update([digest(x),digest(x[384:])])
for ix in ['documents_index','heldout_index']:
    seen.update(v['prefix'] for v in csv.DictReader(open(out/(ix+'.csv'))))
rows=[];index=[]
for tag,j,start,n,T in [('pilot',278,100,8,513),('main',268,3000,1024,513),('confirm',269,2000,512,1025)]:
    xs=[];ix=[];dup=short=0
    for k,s in web(j):
        if k<start:continue
        x=tok.encode(s[:10*T+512],add_special_tokens=False).ids[:T]
        if len(x)<T:short+=1;continue
        h=digest(x)
        if h in seen:dup+=1;continue
        seen.add(h)
        index.append(dict(split=tag,slot=len(xs),shard=j,row=k,prefix=h))
        xs.append(x);ix.append(k)
        if len(xs)==n:break
    assert len(xs)==n
    f=O/(tag+'.npz')
    if not f.exists():np.savez(f,ids=np.asarray(xs,np.int32),row=ix)
    assert np.array_equal(np.load(f)['ids'],xs)
    rows.append(dict(split=tag,shard=j,documents=len(xs),tokens=T,first=ix[0],last=ix[-1],short=short,duplicates=dup,sha256=sha(f)))
    print(rows[-1],flush=True)
write(L/'panels.csv',rows);write(L/'index.csv',index)
for row in csv.DictReader(open(log/'weights.csv')):
    if 'base' in row['checkpoint']:
        assert sha(paths[row['checkpoint']])==row['sha256']
        print(row['checkpoint'],row['sha256'])
