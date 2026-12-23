"""Paired test of computation following structural replacement versus following original K,F."""
from analysis16 import *
def natural(case,split,z):
    w={k[4:]:v.astype(float) for k,v in z.items() if k.startswith('nll_')}
    a=w['native_A']; t=Table(case,split,len(a),a.size)
    t.add('native',a)
    for k,x in w.items():
        t.add('loss_'+k,x-a)
        t.add('abs_'+k,abs(x-a))
        t.add('top_'+k,z['top_'+k])
        t.add('kl_'+k,z['kl_'+k])
        if k[-1:]=='B':
            nm=k[:-2];gain=x-w[nm+'_A']
            t.add('read_'+nm,gain)
            t.add('read_gap_'+nm,gain-w['native_B']+a)
    if 'D_ref' in z:
        for key in ['D','delta']:t.add('energy_'+key,z[key+'_ref']-z[key+'_left'],z[key+'_ref'])
        for name in ['delta16','random16','D16','solve']:
            t.add('vs_pool_'+name,w[name+'_A']-w['pool_A'])
            t.add('kl_vs_pool_'+name,z['kl_'+name+'_A']-z['kl_pool_A'])
    for key in ['k4','k7','k4b']:t.add('error_'+key,z[key+'_error'],z[key[:2]+'_ref'])
    if 'olderK_err' in z:
        for key in ['K','F']:t.add('error_old'+key,z['older'+key+'_err'],z['k7_ref' if key=='K' else 'F_ref'])
    return t.finish()
def sem(case,split,z):
    meta=json.loads((out/(split+'.json')).read_text());j=np.arange(len(meta));ids=np.array([q['t'] for q in meta])
    assert np.array_equal(np.array([q['g'] for q in meta]),np.repeat(np.arange(24),32))
    w={k[2:]:v.astype(float) for k,v in z.items() if k.startswith('a_')}
    gap={k:v[j,ids]-v[j,ids^1] for k,v in w.items()}
    m={k:v[::2] for k,v in gap.items()}
    I={k:v[::2]-v[1::2] for k,v in gap.items()}
    lp={k:v[j,ids+4][::2] for k,v in w.items()}
    t=Table(case,split,24,len(ids)//2)
    for typ,v in [('m',m),('I',I),('logp',lp)]:
        def add(n,a):t.add(typ+'_'+n,a)
        for k,x in v.items():
            add(k,x)
            if k.endswith('_A'):add('gap_'+k[:-2],x-v['native_A'])
            if k.endswith('_B'):
                name=k[:-2]
                def comparison(prefix):
                    a,b,c,d,e=[v[prefix+'_'+s] for s in 'ABCDE']
                    q7=v[prefix+'_q7phrase']-v[prefix+'_q7other'];q8=v[prefix+'_q8phrase']-v[prefix+'_q8other']
                    return dict(read=a-b,ffn=a-c,whole=a-e,interaction=a-b-c+d,q7=q7,q8=q8,dq=q8-q7)
                orig=comparison('native')
                for nm,df in comparison(name).items():
                    add(nm+'_'+name,df)
                    add(nm+'_gap_'+name,df-orig[nm])
    for k,v in m.items():
        if k.endswith('_A'):
            name=k[:-2]
            t.add('acc_'+name,v>0);t.add('changed_'+name,(v>0)!=(m['native_A']>0))
            t.add('top_'+name,w[k][::2,8]!=w['native_A'][::2,8])
            t.add('acc_both_'+name,(v>0)&(v[np.arange(len(v))^4]>0))
    return t.finish()
def run(path):
    case,split=path.stem.split('_joint_')
    with np.load(path) as f:z=dict(f)
    for k,v in z.items():assert np.isfinite(v).all(),(path,k)
    rs=sem(case,split,z) if split.startswith(('action','direct')) else natural(case,split,z)
    dump(path.stem+'.csv',rs)
    print(case,split,' '.join(a['metric']+' %.6f [%.6f,%.6f]' % tuple(a[s] for s in ('est','lo','hi')) for a in rs if a['metric'] in ('m_read_gap_solve','m_dq_gap_solve','loss_solve_A','loss_both_A','read_gap_solve')))
if __name__=='__main__':
    for path in sorted(out.glob('*_joint_*.npz')):run(path)

