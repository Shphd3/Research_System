"""Same-dose and horizon sensitivity, including every strict pass and the finite-label counterfactual."""
import pandas as pd,numpy as np
from cards_stats import js,sha,WORK,dump,first,sys
from scipy.special import expit
from pathlib import Path

def run(folder,dest):
    d=WORK/folder;out=WORK/dest;out.mkdir()
    done=js(d/'done.json');assert done['n']==6000 and done['seeds']==8 and done['states']==12
    settings=js(d/'selected.json')['chosen']
    test=[r for r in js(WORK/'cards1/input.json')['rows'] if r['split']=='test' and r['group']]
    assert len(test)==128
    a=np.array([x['beta']*x['z'] for x in test])
    c=np.array([x['z']==x['y'] for x in test]);assert (c==np.tile([True,False,False,True],32)).all()
    labels=np.array([x['z'] for x in test])
    q=expit(a);h=np.logaddexp(0,a)-a*q
    results=[];windows=[];panels=[];paths=[];errs=[]
    for seed in [0]+list(range(19321,19329)):
        loc=d/str(seed)
        m=js(loc/'receipt.json');assert m['spec']==settings and m['n']==6000 and m['seed']==seed
        assert sha(loc/'final.pt')==m['params'] and sha(loc/'results.npz')==m['sha']
        data=np.load(loc/'results.npz')
        counts=data['samples']
        assert np.allclose(counts.sum((1,2)),1.,atol=1e-6)
        if seed:assert np.array_equal(counts*8192,np.around(counts*8192))
        hold=data['hold'];fit=data['fit'];logit=data['logit']
        for j,(name,lq,lv) in enumerate(settings):
            v=logit[:,j,64:].astype(float)
            kl=np.logaddexp(0,v)-q*v-h
            preference=v*labels>0
            win=preference.reshape(len(v),-1,4)[:,:,1:3].all(-1)
            err=abs(kl.reshape(6001,8,16).mean(2)-hold[:,j,1:]).max()
            assert err<1e-7
            errs.append(err)
            tags=dict(tag=name,seed=seed,qk=lq,v=lv)
            for side in ['fit','hold']:
                u=(fit if side=='fit' else hold)[:,j]
                maxrisk=u[:,1:].max(1);mean=u[:,1:].mean(1);guard=np.maximum.accumulate(u[:,0])<=.001
                for eps in [.1,.08,.06,.05,.04,.03,.02,.01,.006,.005]:
                    for w in [1,100]:
                        hit=first(guard&(maxrisk<=eps),w)
                        raw=first(maxrisk<=eps,w)
                        windows.append(dict(**tags,split=side,eps=eps,w=w,start=hit,confirm=hit+w-1 if hit>=0 else -1,ignore_guard=raw))
                for t in [600,3000,6000]:
                    s=slice(t-99,t+1)
                    r=dict(**tags,split=side,step=t,guard=guard[t],peak=u[:t+1,0].max(),mean=mean[s].mean(),
                        worst=maxrisk[s].mean(),sd=maxrisk[s].std(),best=maxrisk[:t+1].min(),
                        smallest_mean100=np.convolve(maxrisk[:t+1],np.ones(100)*.01,'valid').min(),late=maxrisk[t],
                        ignore=u[s,1:5].mean(),assist=u[s,5:].mean())
                    if side=='hold':
                        r.update(same=kl[s][:,c].mean(),opposite=kl[s][:,~c].mean(),accuracy=preference[s].mean(),
                                 change=win[s].mean(),same_acc=preference[s][:,c].mean(),opp_acc=preference[s][:,~c].mean())
                    results.append(r)
                    for g in range(9):
                        panels.append(dict(**tags,split=side,step=t,group=g,worst=u[s,g].max(),late=u[s,g].mean()))
                for t in range(0,6001,50):
                    paths.append(dict(**tags,split=side,step=t,mean=mean[t],worst=maxrisk[t],public=u[t,0],guard=guard[t]))
    U=pd.DataFrame(results);K=pd.DataFrame(windows)
    for f,t in [('trials',U),('windows',K),('paths',pd.DataFrame(paths)),('classes',pd.DataFrame(panels))]:
        t.to_csv(out/(f+'.csv'),index=False,mode='x')
    rows=[];gates=[];pairs=[]
    for (name,side,t),g in U.groupby(['tag','split','step']):
        x,y=g[g.seed!=0],g[g.seed==0]
        assert len(x)==8 and len(y)==1
        rec=dict(tag=name,split=side,step=t,n=8,guard=x.guard.sum(),expectation_guard=y.guard.iloc[0])
        for k in ['mean','worst','sd','peak','best','smallest_mean100','late','same','opposite','accuracy','change','opp_acc','same_acc']:
            rec[k]=x[k].mean();rec[k+'_min']=x[k].min();rec[k+'_max']=x[k].max();rec[k+'_E']=y[k].iloc[0]
        rows.append(rec)
    for (name,side,e,w),g in K.groupby(['tag','split','eps','w']):
        a=g[g.seed>0].start.values;assert len(a)==8
        gates.append(dict(tag=name,split=side,eps=e,w=w,n=8,passed=(a>=0).sum(),median=np.median(a) if min(a)>=0 else '',
               tail_passed=(g[g.seed>0].ignore_guard>=0).sum(),expectation=g[g.seed==0].start.iloc[0]))
    for (side,t),g in U.groupby(['split','step']):
        for item in ('worst','mean','change','sd'):
            if item=='change' and side=='fit':continue
            piv=g.pivot(index='seed',columns='tag',values=item)
            for cmp in ('d5_QKV','d1_QKV','shared'):
                for arm in piv.columns:
                    if arm==cmp:continue
                    vals=piv[arm]-piv[cmp]
                    pairs.append(dict(split=side,step=t,measure=item,arm=arm,ref=cmp,difference=vals.iloc[1:].mean(),
                        low=vals.iloc[1:].min(),high=vals.iloc[1:].max(),expectation=vals.loc[0]))
    for k,v in [('summary',rows),('rates',gates),('paired',pairs)]:pd.DataFrame(v).to_csv(out/(k+'.csv'),index=False,mode='x')
    dump(out/'checked.json',dict(max_readout_error=float(max(errs)),conditions=len(errs),steps=6000,code=sha(Path(__file__))))
if __name__=='__main__':run(*sys.argv[1:])
