"""Directional effects of a normalized conditional distribution over just the eight action tokens."""
from analysis16 import *
def contrast(w):
    out={k:w['A']-v for k,v in w.items()}
    for t in ['8','9']:
        for key in ['q','a']+(['matchq','matcha'] if t=='8' else []):
            pref=t+key
            out[pref+'gap']=w[pref+'phrase']-w[pref+'other']
            out[pref+'delta']=w[pref+'phrase']-w[pref+'fact']
        out[t+'Ksignal']=w[t+'qfact']-w[t+'afact']
        out[t+'Kwrong']=w[t+'qother']-w[t+'aother']
    out['8deltaMatch']=w['8matchqfact']-w['8matchafact']
    out['8aFvsNoise']=w['8matchafact']-w['8matchrandom']
    for k in ['bias','fixed']:
        out['8improve'+k]=w['8'+k]-w['8old']
    return out
def run(path):
    case,tag=path.stem.split('_core_')
    with np.load(path) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    meta=json.loads((out/(tag+'.json')).read_text());j=np.arange(len(meta));ids=np.array([q['t'] for q in meta])
    t=Table(case,tag,24,len(j)//2)
    raw={k[4:]:v for k,v in z.items() if k.startswith('out_')}
    mg={k:x[j,ids]-x[j,ids^1] for k,x in raw.items()}
    vals=dict(m={k:x[::2] for k,x in mg.items()},I={k:x[::2]-x[1::2] for k,x in mg.items()},other={k:x[1::2] for k,x in mg.items()},
              lp={k:x[j,ids+4][::2] for k,x in raw.items()},acc={k:(x[::2]>0).astype(float) for k,x in mg.items()})
    for label,w in vals.items():
        for key,value in contrast(w).items():t.add(label+'_'+key,value)
    for layer in ['7','8','9']:
        x=z[layer+'conditional'];w=z[layer+'mass']
        for nm,v in [('fact',x-x[j^8]),('phrase',x-x[j^2]),('other',x-x[j^1])]:
            t.add('tv'+layer+nm,abs(v[::2]).sum(-1)*.5)
        t.add('mass'+layer+'asked',w[::2])
        t.add('mass'+layer+'other',w[1::2])
    rs=t.finish();dump(path.stem+'.csv',rs)
    print(path.stem,' '.join(q['metric']+' %.5f [%.5f,%.5f]'%(q['est'],q['lo'],q['hi']) for q in rs if q['metric'] in ['m_8old','I_8old','I_8agap','I_8Ksignal','I_8bias','I_9old']))
if __name__=='__main__':
    for path in sorted(out.glob('*_core_*.npz')):run(path)

