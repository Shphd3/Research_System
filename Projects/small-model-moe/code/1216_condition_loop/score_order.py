"""Read the E07 histories and branch checks; record all predeclared tests."""
from measure import *
def wait(ok):
    z=ok[:,2:]&ok[:,1:-1]&ok[:,:-2]
    w=np.where(z.any(1),z.argmax(1)+3,ok.shape[1]+1)
    assert np.array_equal(w,3+(~np.maximum.accumulate(z,1)).sum(1))
    return w
def read(src,eng=False):
    order=['Spread','First','Last']
    full=[];times=[];checks=[];raw=[]
    worlds=sorted(x for x in src.iterdir() if x.is_dir())
    assert len(worlds)==(1 if eng else 12)
    for folder in worlds:
        w=int(folder.name)
        n,m=(2,4) if eng else (42,256)
        p=folder/'Spread/observations.npz'
        with np.load(p) as av:pr=av['probe'];at=av['at'];lp=av['probe_loss']
        assert np.array_equal(at,([1,3] if eng else [1,16,32,64,128,255]))
        assert np.isfinite(pr).all() and np.isfinite(lp).all()
        warm=load(folder/'warm/warm.json')
        assert warm['tokens']==229376 and warm['scores']['unseen_acc']<=.05 and warm['scores']['unseen_old_acc']>=.95
        targets=None
        for i,arm in enumerate(order):
            r=load(folder/arm/'summary.json')
            with np.load(folder/arm/'observations.npz') as dat:
                h=dat['history'];loss=dat['train_ce'];old=dat['final_old'];cnt=dat['counts'];ids=dat['target']
            assert h.shape==(n,m,10) and loss.shape==(n,m*4) and old.shape==(n,150,4)
            assert np.isfinite(h).all() and np.isfinite(loss).all() and np.isfinite(old).all()
            if targets is None:targets=ids
            assert np.array_equal(targets,ids) and r['steps']==m*4 and r['tokens']==m*560
            assert np.all(h[:,:,8]<=cnt[:,None]) and cnt.min()>0
            immediate=h[:,:,1].astype(bool);post=h[:,:,5].astype(bool);ok=post&(h[:,:,8]==0)
            assert np.isclose(wait(ok).mean(),r['avg']) and np.isclose(old[:,:,1].mean(),r['old'])
            for k in ([4] if eng else [64,128,256]):
                a=ok[:,:k];t=wait(a);last=a[:,-3:].all(1)
                full.append(dict(world=w,arm=arm,epoch=k,n=n,wait=t.mean(),ever=(t<=k).mean(),stable=last.mean(),
                         old=(r['old'] if k==m else None),job_final=(1-h[:,k-1,8]/cnt).mean(),
                         imm=immediate[:,:k].mean(),post=post[:,:k].mean(),joint=a.mean(),
                         early=(t<=4).mean(),first_only=wait(immediate[:,:k]).mean(),old_errors=h[:,:k,8].mean(),
                         imm_p=np.exp(-h[:,:k,0]).mean(),post_p=np.exp(-h[:,:k,4]).mean(),
                         new_final=post[:,k-1].mean(),loss=loss[:,k*4-4:k*4].mean()))
                for z,e in enumerate(ids):
                    raw.append(dict(world=w,arm=arm,epoch=k,rule=e,wait=t[z],stable=int(last[z]),n_old=cnt[z],
                                    final_errors=h[z,k-1,8],final_hit=int(post[z,k-1])))
            for j,t in enumerate(at):
                ref=np.column_stack([h[:,t-1,4:],h[:,t,:4]])
                u=pr[j,i]
                if i==0:
                    err=abs(u-ref)
                    checks.append(dict(world=w,round=t,queries=n,delta=err.max(),changes=(err[:,[1,2,4,7,8]]>0).sum(),loss_delta=np.max(abs(lp[j,i]-loss[:,4*t-3:4*t+1]))))
                    assert err.max()<1e-4 and checks[-1]['changes']==0 and checks[-1]['loss_delta']<1e-4
                for label,v in [('replay',u),('history',ref)]:
                    times.append(dict(world=w,arm=arm,history=label,round=t,n=n,post=v[:,1].mean(),joint=(v[:,1].astype(bool)&(v[:,4]==0)).mean(),
                                      old_errors=v[:,4].mean(),imm_next=v[:,7].mean(),post_p=np.exp(-v[:,0]).mean(),imm_next_p=np.exp(-v[:,6]).mean()))
    return tuple(map(pd.DataFrame,(full,times,checks,raw)))
def score(at):
    root=ROOT/'e07/confirm'/at
    verified(root)
    dst=OUT/f'e07_confirm_{at}';dst.mkdir(exist_ok=True)
    full,times,checks,raw=read(root/'confirm')
    for key,v in zip(['long','times','check','cells'],[full,times,checks,raw]):store(dst,key,v)
    notes={}
    for k in [64,128,256]:
        x=full[full.epoch==k].set_index(['arm','world'])
        a,b,s=[x.loc[l] for l in ['First','Last','Spread']]
        for key,d,c,arms in [('H21',a,b,[a,b]),('H22',s,(a+b)/2,[a,b,s])]:
            r=effect(c.wait-d.wait,121617)
            r.update(stable=float((d.stable-c.stable).mean()),ever=float((d.ever-c.ever).mean()),main=k==256)
            if k==256:
                r.update(old=float((d.old-c.old).mean()),resolution=bool(max(c.ever.mean(),d.ever.mean())>=.2 and min(v.old.mean() for v in arms)>=.95))
                r['quality']=r['stable']>=-.01 and r['old']>=-.01
                r['pass']=bool(r['resolution'] and r['quality'] and r['positive'])
            notes[key+'_'+str(k)]=r
    for label in ['replay','history']:
        x=times[times.history==label].groupby(['arm','world']).mean(numeric_only=True)
        for metric in ['post','joint','imm_next','imm_next_p']:
            v=x.loc['Spread'][metric]-(x.loc['First'][metric]+x.loc['Last'][metric])/2
            notes['H23' if label=='replay' and metric=='imm_next' else label+'_'+metric]=effect(v*100,121617,5)
    immutable(dst/'decisions.json',notes)
    print(full.groupby(['epoch','arm'])[['wait','ever','stable','old','imm','post']].mean().round(5))
    print(times.groupby(['history','arm'])[['joint','post','imm_next']].mean().round(5))
    for lab in ['H21_256','H22_256','H23','history_imm_next']:print(lab,{k:round(z,4) for k,z in notes[lab].items() if k in ['mean','pos','low','high','pass']})
if __name__=='__main__':
    if sys.argv[1]=='smoke':
        a,b,c,d=read(ROOT/'e07/engineering_r01/smoke',True);print(len(a),len(b),len(c),len(d),c.delta.max())
    else:score(sys.argv[1])
