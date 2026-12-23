"""Additional outcomes blinded at P6 registration. Inputs are already authorized and checked in prepare.py."""
from prepare import *
def generate():
    seen=set()
    for z in ['1221_loopstudy','1221_read8v7']:
        for a in (out.parent/z).glob('data_*.npz'):
            seen.update(digest(v) for v in np.load(a)['ids'])
    for x in np.load(out.parent/'1221_loopstudy/matched.npz')['ids']:seen.update([digest(x),digest(x[384:])])
    seen.update(v['prefix'] for v in csv.DictReader(open(out/'documents_index.csv')))
    rows=[];keys=[]
    for tag,j,start,n,L in [('fresh',268,1112,1024,161),('maxctx',269,653,256,1025)]:
        xs=[];ix=[];dup=short=0
        for k,s in web(j):
            if k<start:continue
            x=tok.encode(s[:10*L+512],add_special_tokens=False).ids[:L]
            if len(x)<L:short+=1;continue
            h=digest(x)
            if h in seen:dup+=1;continue
            seen.add(h)
            keys.append(dict(split=tag,slot=len(xs),shard=j,row=k,prefix=h))
            xs.append(x);ix.append(k)
            if len(xs)==n:break
        assert len(xs)==n
        dest=out/(tag+'.npz')
        if dest.exists():assert np.array_equal(np.load(dest)['ids'],xs)
        else:np.savez(dest,ids=np.asarray(xs,np.int32),row=ix)
        rows.append(dict(split=tag,shard=j,documents=len(xs),tokens=L,first=ix[0],last=ix[-1],short=short,duplicates=dup,sha256=sha(dest)))
        print(rows[-1],flush=True)
    write(log/'heldout.csv',rows);write(out/'heldout_index.csv',keys)
if __name__=='__main__':generate()

