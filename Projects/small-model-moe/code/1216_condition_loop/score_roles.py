"""Raw per-world comparisons for joint retrieval and role-specific parameter updates."""
from measure import *
from score_loop import bench
arms=['J','JU','JK','JS','JV','Zero','ZU','ZK']
def comp(v):
    a=np.asarray(v)*100
    lo,hi=np.quantile(np.random.default_rng(121627).choice(a,(20000,len(a)),replace=True).mean(1),[.05/16,1-.05/16])
    pos=int((a>0).sum());neg=int((a<0).sum())
    return dict(mean=a.mean(),low=lo,high=hi,pos=pos,neg=neg,n=len(a),
        positive=bool(pos>=10 and a.mean()>=5 and lo>0 and len(a)==12),
        negative=bool(neg>=10 and a.mean()<=-5 and hi<0 and len(a)==12))
def score(at):
    stage='confirm';src=ROOT/'e14'/stage/at
    dst=OUT/f'e14_{stage}_{at}';dst.mkdir(exist_ok=True)
    r=bench(src,stage,dst,'e14')
    audit=[]
    for w in sorted(x for x in (src/stage).iterdir() if x.is_dir()):
        info={k:load(w/k/'done.json') for k in arms}
        assert set(arms)=={a.name for a in w.iterdir() if a.is_dir()}
        assert len({v['digest'] for k,v in info.items() if k.startswith('J')})==1
        assert len({v['digest'] for k,v in info.items() if k.startswith('Z')})==1
        assert info['Zero']['digest']!=info['J']['digest']
        assert all(info[k]['initial']==info[j]['initial'] for j,k in [('J','Zero'),('JU','ZU'),('JK','ZK')])
        for panel in ['regular','rare']:
            hashes=[];lr=[]
            for k in arms:
                with np.load(w/k/(panel+'_8192.npz')) as u:
                    hashes.append(hashlib.sha256(b''.join(u[s].tobytes() for s in ['gold','table','records','branch','obj','target'])).hexdigest())
                    n=len(u['gold'])
                t=pd.read_csv(w/k/'updates.csv')
                lr.append(hashlib.sha256(t[['step','valid_tokens','lr']].to_numpy().tobytes()).hexdigest())
            assert len(set(hashes))==len(set(lr))==1
            audit.append(dict(world=int(w.name),panel=panel,n=n,signature=hashes[0],timing=lr[0],regular_flow=info['J']['digest'],zero_flow=info['Zero']['digest']))
    a=store(dst,'matching',audit)
    assert len(a)==24 and a.timing.nunique()==1
    f=r[r.subset=='full'].copy()
    f['paired']=(f.branch+f['item'])/2
    x=store(dst,'roles',f[['world','arm','step','panel','n','acc','correct','paired','branch','item','nll','branch_n','item_n','branch_correct','item_correct']])
    final=x[x.step==8192]
    rare=final[final.panel=='rare'].set_index(['arm','world']).sort_index()
    valid=final.pivot(index='world',columns=['arm','panel'],values='acc')
    guards={k:(valid[k]>=.70).all(axis=1) for k in arms}
    usable={k:bool(guards[k].sum()>=10 and rare.loc[k][['branch','item']].mean().min()>=.5) for k in arms}
    out=[]
    for key,b,t,metric in [('H27','J','JU','paired'),('H28','J','JK','paired'),('H28','JS','JK','paired'),('H28','JV','JK','paired')]+[
            ('H29',b,t,k) for b,t in [('JU','ZU'),('JK','ZK')] for k in ('branch','item')]+[
            ('aux',b,t,'paired') for b,t in [('Zero','ZU'),('Zero','ZK'),('J','JV'),('J','JS')]]:
        d=rare.loc[t,metric]-rare.loc[b,metric]
        out.append(dict(hypothesis=key,reference=b,test=t,metric=metric,coeligible=int((guards[t]&guards[b]).sum()),**comp(d)))
    c=store(dst,'effects',out)
    results={k:bool(usable[t] and c[c.hypothesis==k].positive.all()) for k,t in [('H27','JU'),('H28','JK')]}
    for key,t in [('H27','ZU'),('H28','ZK')]:
        v=c[(c.hypothesis=='H29')&(c.test==t)]
        results['H29_'+t]=bool(results[key] and usable[t] and v.coeligible.min()>=10 and v.low.min()>-5)
    results.update(usable=usable,counts={k:int(v.sum()) for k,v in guards.items()})
    immutable(dst/'decisions.json',results)
    print(rare.groupby(level=0)[['acc','paired','branch','item']].mean().round(4))
    print(c[['hypothesis','reference','test','metric','mean','low','high','pos']].round(2).to_string(index=False))
    print(results)
if __name__=='__main__':score(sys.argv[1])
