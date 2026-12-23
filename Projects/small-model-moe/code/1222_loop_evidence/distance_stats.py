from analysis16 import *
def comp(v):
    u,vv=v['A9a'],v['B9b']
    d={k:u-a for k,a in v.items()}
    d['age']=v['A8']-v['A7']
    d['late_cost']=u-v['A7']
    d['dependence']=v['A7']-v['B7']-(u-vv)
    d['excess']=u-v['B7']-d['A8']-d['B9b']
    assert abs(d['age']+d['dependence']-d['excess']).max()<.00001
    for k in ['9a','9b','7','8']:d['earlier_'+k]=v['A'+k]-v['B'+k]
    d['same_reference']=d['earlier_7']-d['earlier_9a']
    d['same_B']=d['earlier_7']-d['earlier_9b']
    d['adapt']=v['B9b']-v['B9a']
    d['gain_if_B']=v['B9b']-v['B7']
    d['gain_if_A']=v['A9a']-v['A7']
    d['write_vs_delete']=v['twiceV0']-v['twicezero']
    return d
def run(path):
    case,tag=path.stem.split('_distance_')
    with np.load(path) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    if 'target' in z:
        n,m=z['target'].shape;t=Table(case,tag,n,n*m)
        vals=dict(loss={k[3:]:-v for k,v in z.items() if k.startswith('ce_')},
                  acc={k[4:]:(v==z['target']).astype(float) for k,v in z.items() if k.startswith('top_')})
    else:
        meta=json.loads((out/(tag+'.json')).read_text());j=np.arange(len(meta));ids=np.array([q['t'] for q in meta]);t=Table(case,tag,24,len(j)//2)
        raw={k[4:]:v for k,v in z.items() if k.startswith('out_')}
        mg={k:x[j,ids]-x[j,ids^1] for k,x in raw.items()}
        vals=dict(m={k:x[::2] for k,x in mg.items()},I={k:x[::2]-x[1::2] for k,x in mg.items()},
              lp={k:x[j,ids+4][::2] for k,x in raw.items()},acc={k:(x[::2]>0).astype(float) for k,x in mg.items()})
    for lab,v in vals.items():
        for k,val in comp(v).items():t.add(lab+'_'+k,val)
    rs=t.finish();dump(path.stem+'.csv',rs)
    print(path.stem,' '.join(x['metric']+' %.5f [%.5f,%.5f]'%(x['est'],x['lo'],x['hi']) for x in rs if x['metric'].split('_')[0] in ['m','loss'] and x['metric'].split('_')[-1] in ['age','dependence','adapt','twiceV0']))
if __name__=='__main__':
    for p in sorted(out.glob('*_distance_*.npz')):run(p)

