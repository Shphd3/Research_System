"""Donor and receiver effects are the two marginal gains in a paired 2x2 design."""
from analysis16 import *
def stats(w):
    v={}
    for area in ['full','hist','word','slot','amt']:
        for pref,own,other in [('','own','other'),('alt','phrase','alt')]:
            z=area+pref
            net=w[area+'8'+own]-w[area+'7'+own]
            wrong=w[area+'8'+other]-w[area+'7'+other]
            pp=net[::2];aa=net[1::2];pa=wrong[::2];ap=wrong[1::2]
            v[z+'PP']=pp;v[z+'AA']=aa;v[z+'PA']=pa;v[z+'AP']=ap
            v[z+'I']=pp-aa
            v[z+'S']=.5*(pp-pa+ap-aa)
            v[z+'R']=.5*(pp+pa-ap-aa)
            v[z+'gap']=v[z+'S']-v[z+'R']
            assert abs(v[z+'I']-v[z+'R']-v[z+'S']).max()<.00001
        if area in ['word','full']:
            for key in ['g','hist','post']:
                p=w[key+area+'8']-w[key+area+'7']
                v[key+area+'m']=p[::2]
                v[key+area+'I']=p[::2]-p[1::2]
                v[key+area+'loss']=v[area+'I']-v[key+area+'I']
    for key in ['K','V','Q','KV','QKV','mis']:
        for layer in ['7','8']:
            a=w['word'+layer+'own']-w['wrong'+layer+key]
            v['damage'+layer+key]=a[::2];v['Idamage'+layer+key]=a[::2]-a[1::2]
    return v
def run(path):
    case,tag=path.stem.split('_receiver_')
    with np.load(path) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    meta=json.loads((out/(tag+'.json')).read_text());j=np.arange(len(meta));ids=np.array([q['t'] for q in meta])
    t=Table(case,tag,24,len(j)//2)
    raw={k[4:]:v for k,v in z.items() if k.startswith('out_')}
    mg={k:x[j,ids]-x[j,ids^1] for k,x in raw.items()}
    lp={k:x[j,4+ids] for k,x in raw.items()}
    vals=dict(m=mg,lp=lp,acc={k:(x>0).astype(float) for k,x in mg.items()})
    for label,w in vals.items():
        for key,value in stats(w).items():t.add(label+'_'+key,value)
    rs=t.finish();dump(path.stem+'.csv',rs)
    print(path.stem,' '.join(q['metric']+' %.5f [%.5f,%.5f]'%(q['est'],q['lo'],q['hi']) for q in rs if q['metric'] in ['m_fullS','m_fullR','m_wordS','m_wordR','m_histS','m_amtS']))
if __name__=='__main__':
    for p in sorted(out.glob('*_receiver_*.npz')):run(p)

