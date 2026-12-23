"""One unique history token, infer retrospectively. Same article resamples for numerator and denominator."""
from analysis16 import *
def stats(case,split,z,keep,kind):
    keys=np.unique(z['row'][keep])
    rows=np.searchsorted(keys,z['row'][keep])
    count=np.bincount(rows)
    n=len(keys);t=Table(case,split,n,int(keep.sum()))
    def add(k,v):
        v=v.reshape(len(v),-1).mean(1)
        t.add(kind+k,np.bincount(rows,weights=v[keep]),count)
    for key in ['a8','a7','s8','s7','dnorm','shamnorm','dot']:
        add(key,z[key])
    add('mass',z['a8']-z['a7'])
    add('absMass',abs(z['a8']-z['a7']))
    add('upHead',z['a8']>z['a7'])
    add('up',(z['a8']-z['a7']).mean(1)>0)
    for key,sg in [('ce_',-1),('margin_',1),('top_',1)]:
        v={k[len(key):]:(x.astype(float)*sg if key!='top_' else (x==z['target']).astype(float)) for k,x in z.items() if k.startswith(key)}
        for k,x in v.items():
            add(key+k,v['A']-x)
        for k in ['shift','shiftEq','random','reverse']:
            add(key+'vs_'+k,v[k]-v['use7mass'])
        add(key+'sufficient',v['add8mass']-v['B'])
        add(key+'rest',v['use7mass']-v['B'])
        add(key+'interaction',v['A']-v['use7mass']-v['swap']+v['swap7mass'])
        add(key+'levelA',v['A']*sg)
    for key in ['B','E','C','use7mass','shift','shiftEq','swap','withinD']:
        a=z['target']==z['top_A'];b=z['target']==z['top_'+key]
        for k,v in [('corrected',a&~b),('spoiled',~a&b)]:add(k+'_'+key,v)
    return t.finish()
def run(p):
    case,split=p.stem.split('_repeat_')
    with np.load(p) as f:z={k:v.astype(float) for k,v in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    rs=stats(case,split,z,z['row']>=0,'')+stats(case,split,z,z['strict']>0,'strict_')
    dump(p.stem+'.csv',rs)
    print(p.stem,rs[0]['groups'],rs[0]['targets'],' '.join('%s %.5f [%.5f,%.5f]' % (e['metric'],e['est'],e['lo'],e['hi']) for e in rs if e['metric'] in ['ce_use7mass','ce_vs_shiftEq','ce_sufficient','ce_interaction','ce_B']))
if __name__=='__main__':
    for p in sorted(out.glob('*_repeat_*.npz')):run(p)

