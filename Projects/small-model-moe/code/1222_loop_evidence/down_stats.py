"""Separate state effect and downstream response by clamping downstream additive terms to A."""
from analysis16 import *
def score(t,z,v,p):
    add=lambda k,x:t.add(p+k,x)
    for k,x in v.items():add(k,v['A']-x)
    for k,a,b in [('whole','A','E'),('read','A','B'),('expert','A','C'),('write','D','E'),('readNoExpert','C','D')]:
        h={nm:v[nm+a]-v[nm+b] for nm in ['','noA','noF','none']}
        for nm,y in h.items():add(k+nm,y)
        add(k+'respA',.5*(h['']-h['noA']+h['noF']-h['none']))
        add(k+'respF',.5*(h['']-h['noF']+h['noA']-h['none']))
        add(k+'respAll',h['']-h['none'])
        add(k+'interact',h['']-h['noF']-h['noA']+h['none'])
    for k in ['rnd','rndState','last','lastEq','scale','rot']:
        add(k+'_vs_D',v['D']-v[k])
        add(k+'_vs_E',v['E']-v[k])
def run(path):
    case,tag=path.stem.split('_down_')
    with np.load(path) as f:z={k:v.astype(float) for k,v in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    if 's_A' in z:
        meta=json.loads((out/(tag+'.json')).read_text())
        j=np.arange(len(meta));ids=np.array([q['t'] for q in meta])
        a={k[2:]:v[j,ids]-v[j,ids^1] for k,v in z.items() if k.startswith('s_')}
        lp={k[2:]:v[j,ids+4][::2] for k,v in z.items() if k.startswith('s_')}
        t=Table(case,tag,24,len(ids)//2)
        score(t,z,{k:v[::2] for k,v in a.items()},'m_')
        score(t,z,{k:v[::2]-v[1::2] for k,v in a.items()},'I_')
        score(t,z,lp,'lp_')
    else:
        n,m=z['ce_A'].shape;t=Table(case,tag,n,n*m)
        score(t,z,{k[3:]:-v for k,v in z.items() if k.startswith('ce_')},'')
    for k,v in z.items():
        if k.startswith(('Aresp','Fresp','off','norm_','cos_')):t.add(k,v)
    rs=t.finish();dump(path.stem+'.csv',rs)
    print(path.stem,' '.join('%s %.5f'%(a['metric'],a['est']) for a in rs if a['metric'].removeprefix('m_') in ('write','writenoF','writenoA','writenone','rot_vs_D','lastEq_vs_D','rnd_vs_D')))
if __name__=='__main__':
    for path in sorted(out.glob('*_down_*.npz')):run(path)

