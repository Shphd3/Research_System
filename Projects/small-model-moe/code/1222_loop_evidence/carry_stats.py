"""P7. Per-pair evidence of occupation clues carried by the state and by the remaining destination context."""
from analysis16 import *
def calc(x):
    vals={}
    for k in 'ABCDE':
        m,s,t,u=[x[k+q] for q in ['00','01','10','11']]
        v=dict(own=m,cross=u,T=(m-u)/2,M=(m+u)/2,U=(m-t+s-u)/4,Q=(m-s+t-u)/4,
               ownRead=(m-t)/2,flipRead=(s-u)/2,att=(x[k+'att0']-x[k+'att1'])/2,
               all=(x[k+'all0']-x[k+'all1'])/2,norm=(m-x[k+'norm'])/2,
               par=(m-x[k+'par'])/2,animal=(m-x[k+'animal'])/2)
        assert abs(v['T']-v['U']-v['Q']).mean()<1.e-7
        for d in ['par','animal','norm','att','all']:v['over_'+d]=v['T']-v[d]
        for q,y in v.items():vals.setdefault(q,{})[k]=y
    return vals
def run(path):
    case,tag=path.stem.split('_carry_')
    with np.load(path) as f:z={k:a.astype(float) for k,a in f.items()}
    assert all(np.isfinite(a).all() for a in z.values())
    q=json.loads((out/f'{tag}.json').read_text())
    t=np.array([r['t'] for r in q]);r=np.arange(len(t))
    assert np.array_equal(t,r//8%2)
    table=Table(case,tag,24,384)
    for label,offset in [('m',0),('logp',4)]:
        a={k:(v[r,t]-v[r,t^1] if offset==0 else v[r,t+4]) for k,v in z.items() if v.ndim>1}
        values=calc(a)
        for head,fn in ([('m',lambda x:x[::2]),('I',lambda x:x[::2]-x[1::2])] if label=='m' else [('logp',lambda x:x[::2])]):
            for k,y in values.items():
                if label=='logp' and k in ['M']:continue
                for name,vec in y.items():table.add('_'.join([head,k,name]),fn(vec))
                for a,b in ['AB','AC','AE','DE','CD','BD']:
                    table.add('_'.join([head,k,a+b]),fn(y[a]-y[b]))
    for v in 'ABCDE':
        own=z[v+'00'][r,t]>z[v+'00'][r,t^1]
        cross=z[v+'11'][r,t]>z[v+'11'][r,t^1]
        table.add('acc_'+v,own[::2]);table.add('altacc_'+v,cross[::2])
        table.add('flipDown_'+v,(own&~cross)[::2]);table.add('flipUp_'+v,(~own&cross)[::2])
    rr=table.finish();dump(path.stem+'.csv',rr)
    print(case,tag,' '.join('%s %+.4f [%+.4f,%+.4f]'%(v['metric'],v['est'],v['lo'],v['hi']) for v in rr if v['metric'] in ['m_T_AB','m_U_AB','m_Q_AB','m_over_animal_AB','I_T_AB','m_T_AC']))
if __name__=='__main__':
    for path in sorted(out.glob('*_carry_*.npz')):run(path)

