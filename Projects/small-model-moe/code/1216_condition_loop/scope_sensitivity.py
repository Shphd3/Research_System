"""Retain E15 cross-batch ties and recompute all nine contrasts both ways."""
from measure import *
from score_loop import rates
from score_scope import metric
def audit(at):
    root=ROOT/'e15/confirm'/at
    verified(root)
    folder=OUT/f'e15_confirm_{at}'
    dest=OUT/f'e15_ties_confirm_{at}';dest.mkdir(exist_ok=True)
    by=pd.read_csv(folder/'read.csv')
    scores=by[(by.panel=='rare')&(by.step==8192)].set_index(['world','arm']).sort_index()
    changes=[];details=[];rows=[]
    for w in range(82401,82413):
        d=root/'confirm'/str(w)/'Rec'
        f=np.load(d/'rare_8192.npz');x=np.load(d/'crossed.npz')
        assert np.array_equal(f['gold'],x['gold'])
        modes={'384':f['pred'],'256':x['native']}
        gold=f['gold'];codes={1:gold[np.arange(len(gold))^1],8:gold[np.arange(len(gold))^8],9:gold[np.arange(len(gold))^9]}
        for j in np.flatnonzero(f['pred']!=x['native']):
            i1,i2=int(f['pred'][j]),int(x['native'][j])
            a,b=[float(f['logits'][j,i-55]) for i in [i1,i2]]
            assert a-b>=0 and a-b<1e-4
            details.append(dict(world=w,index=j,truth=gold[j],p384=i1,p256=i2,first=a,second=b,gap=a-b))
        for name,native in modes.items():
            result=rates(native,gold)
            est=[(native==gold).mean()]+[(x['natural_'+h+'_'+a]==codes[bit]).mean() for h in ['addr','code'] for a,bit in [('branch',8),('item',1)]]
            diag=codes[9];h26=[]
            for i,j in [('branch','item'),('item','branch')]:
                bas=max((r==diag).mean() for r in [native,x['K_addr_'+i],x['V_code_'+j]])
                h26.append((x['double_'+i+'_'+j]==diag).mean()-bas)
            if name=='384':
                for col in ['acc','branch','item']:
                    assert np.isclose(result[col],scores.loc[(w,'Rec'),col])
            rows.append(dict(world=w,batch=name,branch=result['branch'],item=result['item'],paired=(result['branch']+result['item'])/2,
                       acc=result['acc'],addressable=int(min(est)>=.70),base=int(est[0]>=.7),H26=np.mean(h26)*100))
    a=store(dest,'base',rows)
    if details:store(dest,'ties',details)
    ref=pd.read_csv(folder/'tests.csv')
    x=pd.read_csv(folder/'checks.csv').set_index('world')
    for name,block in a.groupby('batch'):
        u=block.set_index('world')
        q={t:100*(u.paired-scores.xs(k,level='arm').paired) for t,k in [('H44','J'),('H45','Pad')]}
        for t,k in [('H46','ZeroRec'),('H47','Row')]:
            for f in ['branch','item']:q[t+'_'+f]=100*(scores.xs(k,level='arm')[f]-u[f])
        q.update(H48_crossed=u.H26,H48_content=x.H25,H48_address=x.H24)
        for r in ref.itertuples():
            z=metric(q[r.name].values,r.name,r.kind)
            if (name=='384' and r.name!='H48_crossed') or (name=='256' and r.name=='H48_crossed'):
                assert np.allclose([r.mean,r.low,r.high],[z['mean'],z['low'],z['high']])
            changes.append(dict(batch=name,**z,qualified=int(u.base.sum()),cross_base=int(u.addressable.sum())))
    df=store(dest,'contrasts',changes)
    a,b=[df[df.batch==k].set_index('name') for k in ['256','384']]
    flags=['positive','negative','retained','qualified','cross_base']
    h=dict(cases=len(details),decision_agrees=bool((a[flags]==b[flags]).all().all()),
           difference=float((a['mean']-b['mean']).abs().max()),limit_shift=float((a[['low','high']]-b[['low','high']]).abs().max().max()))
    immutable(dest/'decisions.json',h);print(h)
if __name__=='__main__':audit(sys.argv[1])
