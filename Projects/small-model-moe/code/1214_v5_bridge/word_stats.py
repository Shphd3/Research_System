"""Recheck whole training histories. A run that failed any guard is censored, even if it later recovers."""
import sys,json,numpy as np,csv
from natural_stream import WORK,fcsv,dump,sha

def js(p):return json.load(open(p))
def first(b,n):
    # Independently verify window start via run boundaries.
    u=np.flatnonzero(np.diff(np.r_[0,b,0]))
    starts=u[::2][(u[1::2]-u[::2])>=n]
    i=int(starts[0]) if starts.size else -1
    assert i<0 or b[i:i+n].all()
    return i

def run(d,out):
    done=js(d/'done.json');form=done['rep']; keys=list(range(17121 if form=='span' else 17221,17129 if form=='span' else 17229))
    spec=js(d/'selected.json')['conditions'];gates=[];stats=[];paths=[];detail=[];panel=[]
    groups={'all':slice(1,25),'ignore':slice(1,13),'joint':slice(13,25)}
    init=np.load(d/'initial.npz')
    for name in init.files:
        split,ablation=name.split('_')
        for which,sl in {'common':slice(0,1),**groups}.items():
            h=init[name][0,sl]
            r=dict(form=form,split=split,drop=ablation,group=which,mean=h[:,0].mean(),worst=h[:,0].max(),correct=h[:,1].mean(),mass=h[:,2].mean())
            panel.append(r)
    for s in keys:
        path=d/str(s);info=js(path/'conditions.json')
        assert spec==info['spec'] and info['sha']==sha(path/'scores.npz') and info['state']==sha(path/'final.pt')
        z=np.load(path/'scores.npz');u=z['history']
        c=z['counts']
        assert u.shape==(8001,9,25,3) and (c.sum(1)==256).all() and np.isfinite(u).all() and np.isfinite(z['train']).all()
        assert np.max(abs(u[0]-init['test_None']))<2.e-6
        for j,(tag,qk,v) in enumerate(spec):
            item=dict(form=form,seed=s,tag=tag,qk=qk,v=v)
            h=u[:,j].astype(float)
            pc=h[:,0,0];acc=h[:,0,1]
            base=(pc[0]<=.01) and (acc[0]>=.99)
            ok=(np.maximum.accumulate(pc)<=pc[0]+.005)&(np.minimum.accumulate(acc)>=acc[0]-.01)
            ko=np.flatnonzero(~ok)
            r=dict(**item,load=z['load'][:,j].mean(),start_qualified=base,stable=ok[-1],guard=base and ok[-1],first_fail=int(ko[0]) if ko.size else -1,
                start_risk=pc[0],start_acc=acc[0],max_public=pc.max(),min_acc=acc.min(),end_public=pc[-100:].mean(),end_acc=acc[-100:].mean())
            for g in range(25):
                detail.append(dict(**item,group=g,count=c[:,g].sum(),zero=(c[:,g]==0).mean(),risk0=h[0,g,0],end100=h[-100:,g,0].mean(),
                   top1=h[-100:,g,1].mean(),mass=h[-100:,g,2].mean(),last=h[-1,g,0]))
            for which,sl in groups.items():
                mx=h[:,sl,0].max(1)
                for e in [.02,.01,.006,.005]:
                    for w in [1,100]:
                        i=first(ok&base&(mx<=e),w)
                        gates.append(dict(**item,task=which,eps=e,w=w,start=i,confirm=i+w-1 if i>=0 else -1,tail_only=first(mx<=e,w)))
                for title,val in dict(worst=mx[-100:].mean(),best=mx.min(),mean=h[-100:,sl,0].mean(),top1=h[-100:,sl,1].mean(),mass=h[-100:,sl,2].mean(),
                              worst_last=int(h[-1,sl,0].argmax())+sl.start).items():
                    r[which+'_'+title]=val
            stats.append(r)
            for a in sorted(set(list(range(0,8001,50))+[1,5,10,20,30])):
                paths.append(dict(**item,step=a,public=pc[a],accuracy=acc[a],mean=h[a,1:,0].mean(),worst=h[a,1:,0].max(),
                    ignore=h[a,1:13,0].max(),joint=h[a,13:,0].max(),mass=h[a,1:,2].mean()))
    for name,rows in [('initial',panel),('conditions',stats),('detail',detail),('paths',paths),('gates',gates)]:fcsv(out/(name+'.csv'),rows)
    summary=[];rates=[];comparisons=[]
    for tag,*_ in spec:
        part=[r for r in stats if r['tag']==tag];assert len(part)==8
        row=dict(form=form,tag=tag,qk=part[0]['qk'],v=part[0]['v'],n=8)
        for k in ['start_qualified','stable','guard']:row[k]=sum(int(v[k]) for v in part)
        for k in ['load','start_risk','start_acc','max_public','min_acc','end_public','end_acc']+[a+'_'+b for a in groups for b in ['mean','worst','best','top1','mass']]:
            a=np.array([v[k] for v in part])
            row[k]=a.mean();row[k+'_min']=a.min();row[k+'_max']=a.max()
        summary.append(row)
        print(tag,row['guard'],*[round(row[k],6) for k in ('all_worst','ignore_worst','joint_worst','min_acc')])
        for which in groups:
            for e in [.02,.01,.006,.005]:
                for w in [1,100]:
                    selected=[r for r in gates if r['task']==which and r['eps']==e and r['w']==w]
                    filtered=[r for r in selected if r['tag']==tag]
                    assert [r['seed'] for r in filtered]==keys
                    t=np.array([v['start'] for v in filtered]);u=np.array([v['tail_only'] for v in filtered])
                    rates.append(dict(form=form,tag=tag,task=which,w=w,eps=e,n=8,passed=sum(t>=0),tail_only=sum(u>=0),
                        median=np.median(t) if min(t)>=0 else '',minimum=min(t) if min(t)>=0 else '',maximum=max(t) if min(t)>=0 else '',
                        median_confirm=np.median(t)+w-1 if min(t)>=0 else '',median_tail_only=np.median(u) if min(u)>=0 else ''))
                    if which=='all' and min(t)>0:
                        for cmp,*_ in spec:
                            base=[r for r in selected if r['tag']==cmp]
                            assert [r['seed'] for r in base]==keys
                            b=np.array([r['start'] for r in base])
                            if min(b)>0:
                                rel=b/t
                                comparisons.append(dict(form=form,base=cmp,tag=tag,w=w,eps=e,median_start=np.median(rel),min_start=rel.min(),max_start=rel.max(),
                                    median_confirm=np.median((b+w-1)/(t+w-1)),wins=sum(rel>1)))
    fcsv(out/'summary.csv',summary);fcsv(out/'rates.csv',rates)
    if comparisons:fcsv(out/'matched.csv',comparisons)
    dump(out/'audit.json',dict(**done,report='start 0 included, public prefix guard through confirmation, every step, tail-only never used to claim speed',steps_tested=8*8001*9))
if __name__=='__main__':
    out=WORK/sys.argv[2];out.mkdir();run(WORK/sys.argv[1],out)
