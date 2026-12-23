from analysis16 import *
from math import comb
def contrast(q):
    c='HBCWOR';v={}
    for k in '789':
        def score(p):return q[k+(''.join(t for t in c if t in p) or 'z')]
        for t in c:
            other=c.replace(t,'');v[k+t]=0.
            for i in range(32):
                sub=''.join(l for j,l in enumerate(other) if (i>>j)&1)
                v[k+t]+=(score(sub+t)-score(sub))/(6*comb(5,len(sub)))
        v[k+'total']=score(c)-score('')
        v[k+'detail']=v[k+'C']+v[k+'W']
        v[k+'others']=v[k+'total']-v[k+'B']
        v[k+'BvsW']=v[k+'B']-v[k+'W']
        v[k+'BvsOthers']=v[k+'B']-v[k+'others']
        assert abs(sum(v[k+t] for t in c)-v[k+'total']).max()<1e-6
    for a,b in [('7','8'),('8','9'),('7','9')]:
        for k in list(c)+['total','detail','BvsW']:
            v[b+'minus'+a+k]=v[b+k]-v[a+k]
    return v
def run(p):
    case,tag=p.stem.split('_alloc_')
    with np.load(p) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    meta=json.loads((out/(tag+'.json')).read_text());j=np.arange(len(meta));ids=np.array([q['t'] for q in meta])
    t=Table(case,tag,24,len(j)//2)
    mg={k:x[j,ids]-x[j,ids^1] for k,x in z.items()}
    lp={k:x[j,4+ids] for k,x in z.items()}
    for label,w in [('m',mg),('lp',lp)]:
        for key,value in contrast(w).items():
            t.add(label+'_'+key,value.reshape(-1,2).mean(1))
            t.add(label+'ask_'+key,value[::2])
    rs=t.finish();dump(p.stem+'.csv',rs)
    print(p.stem,' '.join(q['metric']+' %.5f [%.5f,%.5f]'%(q['est'],q['lo'],q['hi']) for q in rs if q['metric'] in ['m_7B','m_8B','m_8W','m_9B','m_9W','m_9minus7W']))
if __name__=='__main__':
    for p in sorted(out.glob('*_alloc_*.npz')):run(p)

