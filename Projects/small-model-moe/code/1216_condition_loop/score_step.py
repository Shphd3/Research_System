"""Audit four exceptional epochs from original per-token records. Re-run all local interventions, CPU."""
from common import *
from e09_audit import CASES,ALL,load_world,root,mix,init,refs,t,VERSIONS,Writes,VOCAB
from measure import OUT,verified,store,immutable
import pandas as pd
def run(at):
    torch.set_num_threads(3)
    src=ROOT/f'e09/audit/{at}'
    cert=verified(src)
    pointers={m['path']:m['sha256'] for m in jload(ROOT/'registry'/(cert['outputs'][0]+'.json'))['members']}
    assert len(pointers)==8
    dst=OUT/f'e09_steps_confirm_{at}'
    dst.mkdir(exist_ok=True)
    records=[];checks=[];history=[];lines=[];names=[]
    for seed,rule,arm,start,end in CASES:
        d=src/'audit'/str(seed)
        log=jload(d/'done.json');arr=np.load(d/'step.npz')
        assert (seed,rule,arm,start,end)==tuple(log[k] for k in ['world','rule','arm','begin','end'])
        assert all(e['changed']==e['max']==0 for e in log['checks'])
        assert log['steps']==(end-start)*168 and log['targets']==(end-start)*23520
        key=dict(world=seed,rule=rule,arm=arm,epoch=end)
        orig=root()/str(seed)/rule/'measure.npz'
        assert refs()[str(orig)]==sha(orig)
        base=np.load(orig)['history'][ALL.index(arm)]
        w,z=load_world(seed,'cpu');i=ALL.index(arm)
        h=arr['native'];u=arr['updates'];a=arr['mix'];ix=arr['old'];new=arr['rare']
        assert np.array_equal(ix,w.reg) and np.array_equal(new,w.rare)
        assert np.array_equal(h[[0,-1]],base[[end-1,end]]) and h.shape==(169,192,4)
        assert a.shape==(18,192,4) and np.isfinite(a).all()
        delta=np.diff(h[:,ix,0].astype('float64').mean(1));cursor=int(np.argmax(delta))+1
        assert cursor==log['cursor'] and np.allclose(u[:,5],delta) and abs(log['max_rise']-delta[cursor-1])<1e-8
        assert np.array_equal(a[[0,15]],h[[cursor-1,cursor]])
        step=168*(end-1)+cursor
        assert step==log['step']==u[cursor-1,0]
        part=(cursor-1)%4;col=(cursor-1)//4
        s,n=[(0,1),(1,13),(14,13),(27,13)][part]
        sentence=z['joint'][end-1,col,s:s+n];stamp=z['bank'][VERSIONS.index(rule)].reshape(-1,15)
        assert np.array_equal(stamp[sentence],arr['batch'])
        for j,phrase in enumerate(log['phrase']):
            assert phrase==' '.join(VOCAB[v] for v in arr['batch'][j])
            lines.append(dict(key,step=step,batch_n=n,index=j,seq=int(sentence[j]),words=phrase))
        states=[]
        for name in ['before','after']:
            file=d/(name+'.pt');assert sha(file)==pointers[str(file)]
            st=torch.load(file,map_location='cpu',weights_only=False)
            assert st['step']==step-(name=='before') and st['tokens']==log['absolute_targets']-14*n*(name=='before')
            assert st['world']==seed and st['variant']==rule and st['names']==ALL
            states.append(st)
        m=Writes.restore(w,z,init(seed,'cpu'),states[0])
        check=mix(m,*states,t(stamp[3::4],w),i)
        flip=int((check[:,:,2]!=a[:,:,2]).sum())
        gap=float(np.abs(check[:,:,[0,3]]-a[:,:,[0,3]]).max())
        assert gap<.002
        for j,k in enumerate(h):
            v,kc=np.unique(k[ix,2].astype('int64'),return_counts=True)
            history.append(dict(key,step=(end-1)*168+j,cursor=j,old=int(k[ix,1].sum()),rare=int(k[new,1].sum()),
                old_ce=k[ix,0].mean(dtype=np.float64),rare_ce=k[new,0].mean(dtype=np.float64),
                top=VOCAB[v[kc.argmax()]],n_top=kc.max()))
        for j,k in enumerate(a):
            rec=dict(key,step=step,cursor=cursor,part=part,batch_n=n,mask=j,
                old=int(k[ix,1].sum()),rare=int(k[new,1].sum()),old_ce=k[ix,0].mean(dtype=np.float64),
                rare_ce=k[new,0].mean(dtype=np.float64),cpu_old_ce=check[j,ix,0].mean(dtype=np.float64),
                change=(k[ix,0].astype(float)-a[0,ix,0]).mean())
            records.append(rec)
        x=a[:,ix,0].mean(1,dtype=np.float64)
        y=x-x[0]
        counts=sum(r['n'] for r in log['checks'])
        checks.append(dict(key,step=step,absolute_targets=log['absolute_targets'],cursor=cursor,replayed=log['steps'],
                    compared=counts,all_equal=True,rise=y[15],branch=y[1],shared=y[14],interaction=y[15]-y[1]-y[14],
                    branch_fraction=y[1]/y[15],shared_fraction=y[14]/y[15],max_error=gap,changed=flip,label_count=check[:,:,2].size))
    store(dst,'mix',records);store(dst,'timeline',history);store(dst,'batches',lines)
    table=store(dst,'verified',checks)
    assert len(lines)>=4 and sum(table.replayed)==7056 and len(records)==72 and len(history)==676
    print(table.round(6).to_string(index=False))
if __name__=='__main__':run(sys.argv[1])
