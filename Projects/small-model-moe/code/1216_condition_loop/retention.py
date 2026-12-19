"""Explicitly retrospective. Earliest three successes with zero reversals through the final check."""
from measure import *
def last_three(ok):
    assert ok.shape[1]==64
    k=np.arange(64)[None]+1
    after=np.where(~ok,k,0).max(axis=1)
    continuous=np.minimum(65,after+3)
    valid=np.logical_and.accumulate(ok[:,::-1],axis=1)[:,::-1]
    j=3+(~valid[:,:62]).sum(1)
    assert np.array_equal(continuous,j)
    at=ok[:,2:]&ok[:,1:-1]&ok[:,:-2]
    both=np.where(at.any(axis=1),at.argmax(axis=1)+3,65)
    assert np.all(continuous>=both)
    ending=at[:,-1]
    assert np.array_equal(ending,continuous<=64)
    return both,continuous,after,ending
def run(exp,tag,at):
    root=ROOT/exp/tag/at
    verified(root)
    dst=OUT/f'{exp}_{tag}_{at}'
    bench=pd.read_csv(dst/('p3.csv' if exp=='e05' else 'online.csv')).set_index(['world','arm'])
    totals=[];entries=[]
    for folder in sorted(x for x in (root/tag).iterdir() if x.is_dir()):
        w=int(folder.name)
        a=load(folder/'P3/completed.json')
        f=np.load(folder/'P3/measure.npz')
        r,c=f['rare'],f['reg']
        for lab,z in zip(a['arms'],f['history'][:,1:]):
            correct=z[:,r,1].T.astype(bool)
            common=np.stack([z[:,c[c%16==i%16],1].all(axis=1) for i in r])
            ok=correct&common
            first,keep,last,end=last_three(ok)
            x=bench.loc[w,lab]
            assert np.allclose([first.mean(),end.mean()],[x.wait,x.stable])
            rev=(last>first)
            assert np.all(rev==(keep>first))
            counts=(np.arange(1,65)[None]>first[:,None])&~ok
            old=counts&~common;new=counts&~correct
            totals.append(dict(world=w,arm=lab,wait=first.mean(),through=keep.mean(),stability_cost=(keep-first).mean(),
                    reversed=rev.mean(),ever=(first<=64).mean(),stable=end.mean(),fell_off=(~end&(first<=64)).mean(),recovered=(rev&end).mean(),
                    new_only=(new&~old).sum(),old_only=(old&~new).sum(),joint=(new&old).sum(),available=int((64-np.minimum(64,first)).sum())))
            for i,v in enumerate(r):
                entries.append(dict(world=w,arm=lab,id=v,first=first[i],through=keep[i],last_failure=last[i],old_failure=int(old[i].sum()),new_failure=int(new[i].sum())))
    store(dst,'through_cells',entries)
    p=store(dst,'through',totals)
    mean=p.groupby('arm').mean(numeric_only=True)
    print(mean[['wait','through','reversed','fell_off','recovered','old_only','new_only']].round(3).to_string())
if __name__=='__main__':run(*sys.argv[1:])
