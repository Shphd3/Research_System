"""24 paired contrasts, factorial source attribution, no answer selection."""
from analysis16 import *
from itertools import permutations
def contrast(w):
    s=dict(A=w['A'],B=w['B'],whole=w['A']-w['E'],read=w['A']-w['B'],expert=w['A']-w['C'])
    for key,v in w.items():
        if not key.startswith('j'):s['lose_'+key]=w['A']-v
    for stem in ['J','perp']:
        control=sum(w['rand'+stem+str(i)] for i in range(4))/4
        s['match'+stem]=control-w['no'+stem]
        s['rand'+stem]=w['A']-control
    for q in ['q','nq','hq']:
        for t in ['7','8']:
            s[q+t]=w[q+t+'phrase']-w[q+t+'other']
        s[q+'gap']=s[q+'8']-s[q+'7']
    def at(xs):return w['j'+(''.join(k for k in 'XOUF' if k in xs) or 'z')]
    for k in 'XOUF':s['share'+k]=0.
    for x in permutations('XOUF'):
        for j,k in enumerate(x):s['share'+k]+=(at(x[:j+1])-at(x[:j]))/24.
    s['shareTotal']=at('XOUF')-at('')
    assert abs(s['shareTotal']-sum(s['share'+k] for k in 'XOUF')).max()<.00001
    s['shareAdded']=s['shareTotal']-s['shareX']
    return s
def run(path):
    case,tag=path.stem.split('_cross_')
    with np.load(path) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    meta=json.loads((out/(tag+'.json')).read_text())
    j=np.arange(len(meta));ids=np.array([q['t'] for q in meta])
    other=np.array([q['l']+2 for q in meta])
    t=Table(case,tag,24,len(j)//2)
    raw={k[4:]:v for k,v in z.items() if k.startswith('out_')}
    mg={k:x[j,ids]-x[j,ids^1] for k,x in raw.items()}
    pet={k:x[j,other]-x[j,other^1] for k,x in raw.items()}
    lp={k:x[j,ids+4][::2] for k,x in raw.items()}
    vals=dict(m={k:x[::2] for k,x in mg.items()},I={k:x[::2]-x[1::2] for k,x in mg.items()},other={k:x[1::2] for k,x in mg.items()},
              lp=lp,pet={k:x[1::2] for k,x in pet.items()},acc={k:(x[::2]>0).astype(float) for k,x in mg.items()})
    for pre,v in vals.items():
        for k,x in contrast(v).items():t.add(pre+'_'+k,x)
    for k,v in z.items():
        if k.startswith('norm'):t.add(k,v[::2])
        if k.startswith('mass'):
            for suffix,x in [('ask',v[::2]),('other',v[1::2]),('gap',v[::2]-v[1::2])]:t.add(k+'_'+suffix,x)
    for sl in ['job','animal','history','suffix']:
        w=z['mass8'+sl]-z['mass7'+sl]
        t.add(sl+'gap',w[::2]-w[1::2])
    t.add('perpShare',z['normPerp']**2,z['normJ']**2)
    t.add('cumJ',z['normJ']**2,z['normU']**2)
    rows=t.finish();dump(path.stem+'.csv',rows)
    print(path.stem,' '.join(t['metric']+' %.5f [%.5f,%.5f]'%(t['est'],t['lo'],t['hi']) for t in rows if t['metric'] in ['m_lose_noJ','I_lose_noJ','I_matchperp','I_shareU','I_lose_pre','I_lose_x8']))
if __name__=='__main__':
    for path in sorted(out.glob('*_cross_*.npz')):run(path)

