"""Same-job pairs with different correct words. H49 is retrospective. H50 uses within-pair random regrouping."""
from measure import *
FIELDS=['default_pair','same_nondefault','both_right','other','either_default','same_target']
def events(p,a,b,gold,base):
    # condition by pass by pair
    u=p[:,:,a];v=p[:,:,b]
    x=gold[a];y=gold[b];d=base[a%16]
    assert ((x!=d)&(y!=d)&(x!=y)).all()
    eq=u==v;correct=(u==x)&(v==y)
    same=eq&(u!=d)
    z=np.stack([eq&(u==d),same,correct,(~eq)&(~correct),(u==d)|(v==d),same&((u==x)|(u==y))],-1)
    assert (z[...,:4].sum(-1)==1).all()
    return z
def summarize(exp,at):
    eng=at=='smoke';flag=exp=='e06'
    root=ROOT/'local-engineering/sm08a' if eng else ROOT/exp/'confirm'/at
    if not eng:verified(root)
    dest=ROOT/'local-engineering/coscore08' if eng else OUT/f'{exp}_coanswer_confirm_{at}'
    dest.mkdir(exist_ok=True)
    pairs=[];stats=[];curves=[];elig=[];individual=[]
    for sub in sorted((root/('smoke' if eng else 'confirm')).glob('*')):
        if not sub.is_dir():continue
        world=int(sub.name)
        src=ROOT/'inputs'/(exp+'_confirm')/(sub.name+'.npz')
        assert hashlib.sha256(src.read_bytes()).hexdigest()==load(src.parent/'manifest.json')[src.name]
        z=np.load(src)
        for vi,rule in enumerate(['Marked'] if flag else ['Native','Rotated']):
            wd=sub/('P3' if flag else rule)
            meta=load(wd/'completed.json');f=np.load(wd/'measure.npz')
            key=meta['arms'];r=np.sort(f['rare']);c=f['reg']
            truth=(z['bank'] if flag else z['bank'][vi])[:,3,12]
            base=np.array([truth[c[c%16==j][0]] for j in range(16)])
            assert (base[c%16]==truth[c]).all() and (base[r%16]!=truth[r]).all()
            ia,ib=np.triu_indices(42,1);a,b=r[ia],r[ib]
            keep=(a%16==b%16)&(truth[a]!=truth[b])
            a,b=a[keep],b[keep]
            labels=['Together','Apart'] if flag else ['Rand1','Rand2','Rand3']
            if flag:
                q=z['posterior'][[[g['arm'] for g in meta['groups']].index(l) for l in labels]]
                assert (q.sum(-1)==1).all() and np.isin(q,[0,1]).all()
                g=q.argmax(2)
            else:g=z['groups'][[key.index(l)-4 for l in labels]]
            route=g[:,a]==g[:,b]
            varying=route.any(0)&(~route).any(0)
            if flag:assert not route[1].any()
            rat=route.sum(0)
            eligible=dict(world=world,rule=rule,total=len(a),varying=varying.sum(),never=(rat==0).sum(),always=(rat==len(g)).sum())
            elig.append(eligible)
            history=f['history'][[key.index(l) for l in labels],1:]
            pred=history[...,2].astype(int)
            assert np.array_equal((pred==truth),history[...,1])
            assert pred.shape[1]==(2 if eng else 64)
            obs=events(pred,a,b,truth,base).astype(float)
            for subset,which in [('switch',varying)]+([('control',~varying)] if flag else []):
                if not which.any():continue
                ref=route[:,which] if subset=='switch' else np.tile([[1],[0]],(1,which.sum())).astype(bool)
                for group,mask in [('same' if subset=='switch' else 'together_other',ref),('different' if subset=='switch' else 'apart_other',~ref)]:
                    head=dict(world=world,rule=rule,subset=subset,group=group)
                    assert mask.sum(0).min()>=1
                    val=(obs[:,:,which,:]*mask[:,None,:,None]).sum(0)/mask.sum(0)[None,:,None]
                    assert np.allclose(val[...,:4].sum(-1),1)
                    for ep,row in enumerate(val.mean(1),1):
                        curves.append(dict(head,n=which.sum(),epoch=ep,**dict(zip(FIELDS,row))))
                    for stage,l in [('end',val[-3:]),('all',val)]:
                        short=l.mean(0)
                        stats.append(dict(head,n=which.sum(),period=stage,**dict(zip(FIELDS,short.mean(0)))))
                        for i,idx in enumerate(np.where(which)[0]):
                            pairs.append(dict(head,period=stage,a=a[idx],b=b[idx],ways=mask[:,i].sum(),
                                      **dict(zip(FIELDS,short[i]))))
            for ii,(lo,hi) in enumerate(zip(a,b)):
                for kk,lab in enumerate(labels):
                    x=pred[kk,:,lo];y=pred[kk,:,hi]
                    individual.append(dict(world=world,rule=rule,a=lo,b=hi,policy=lab,group_a=g[kk,lo],group_b=g[kk,hi],
                          same=int(route[kk,ii]),switched=varying[ii],equal_all=int(np.array_equal(x,y)),
                          **dict(zip(FIELDS,obs[kk,-3:,ii,:].mean(0)))))
    s=store(dest,'worlds',stats);k=store(dest,'eligible',elig)
    store(dest,'pairs',pairs);store(dest,'by_policy',individual);store(dest,'curves',curves)
    if eng:return
    out=[];support={}
    for rule,b in k.groupby('rule'):
        assert len(b)==12
        tmp=s[(s.rule==rule)&(s.period=='end')&(s.subset=='switch')].set_index(['group','world']).sort_index()
        if len(tmp)==0:
            support[rule]=False
            for f in ['same_nondefault','both_right']:out.append(dict(rule=rule,test=f,n=0,positive=False,negative=False))
            continue
        v=tmp.loc['same'];w=tmp.loc['different']
        assert v.index.equals(w.index) and len(v)==(b.varying>0).sum()
        tag=True
        for f,sign in [('same_nondefault',1),('both_right',-1)]:
            dif=sign*100*(v[f]-w[f]).to_numpy()
            lo,hi=np.quantile(np.random.default_rng(121649).choice(dif,(20000,len(dif))).mean(1),[.05/12,1-.05/12])
            pos=int((dif>0).sum());neg=int((dif<0).sum())
            yes=bool(len(dif)==12 and pos>=10 and dif.mean()>=5 and lo>0)
            no=bool(len(dif)==12 and neg>=10 and dif.mean()<=-5 and hi<0)
            tag=tag and yes
            out.append(dict(rule=rule,test=f,total=int(b.total.sum()),pairs=int(b.varying.sum()),n=len(dif),same=100*v[f].mean(),different=100*w[f].mean(),
                 mean=dif.mean(),low=lo,high=hi,pos=pos,neg=neg,positive=yes,negative=no))
        support[rule]=tag
    print(store(dest,'tests',out).round(4).to_string(index=False))
    immutable(dest/'decision.json',dict(hypothesis='H49' if flag else 'H50',rules=support,joint=all(support.values()),retrospective=flag))
if __name__=='__main__':summarize(*sys.argv[1:])
