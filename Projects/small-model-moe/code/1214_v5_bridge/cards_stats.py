"""Check every known-probability and public guard window. The fit and unseen prompts remain separate."""
import numpy as np,sys,json,csv
from natural_stream import WORK,fcsv,dump,sha
from collections import defaultdict
def js(p):return json.load(open(p))
def first(ok,w):
    ind=np.flatnonzero(np.convolve(ok.astype(np.int32),np.ones(w),'valid')==w)
    return int(ind[0]) if len(ind) else -1
def run(d,out):
    done=js(d/'done.json')
    spec=js(d/'selected.json')['chosen']
    test=[r for r in js(WORK/'cards1/input.json')['rows'] if r['split']=='test']
    assert len(test)==192
    z=np.array([r['z'] for r in test])
    c=np.array([r['z']==r['y'] for r in test])
    assert (c==np.tile([True,False,False,True],48)).all()
    ai=np.array([np.nan if r['kind']==0 else r['beta']*r['z'] for r in test])
    q=1./(1+np.exp(-ai[64:]))
    H=np.logaddexp(0,ai[64:])-ai[64:]*q
    curves=[];conditions=[];gates=[];bysplit=[];detail=[]
    maxima=[]
    for s in [0]+list(range(19221,19229)):
        path=d/str(s);info=js(path/'receipt.json')
        assert spec==info['spec'] and info['sha']==sha(path/'results.npz')
        data=dict(np.load(path/'results.npz'))
        x=data['logit'].astype(float)
        W=data['samples']
        assert np.allclose(W.sum(axis=(1,2)),1,atol=1.e-6)
        if s:assert np.all(np.equal(np.rint(W*8192),W*8192))
        risk=np.logaddexp(0,x[:,:,64:])-q*x[:,:,64:]-H
        er=abs(risk.reshape(601,len(spec),8,-1).mean(-1)-data['hold'][:,:,1:]).max()
        assert er<1e-7
        maxima.append(er)
        t=x*z
        pref=(t>0)
        tail=pref[:,:,64:]
        switched=tail.reshape(601,len(spec),-1,4)[:,:,:,1:3].all(-1)
        cc=c[64:]
        md=dict(same_color=risk[:,:,cc].mean(2),opp_color=risk[:,:,~cc].mean(2),hold_acc=tail.mean(-1),
             opp_acc=tail[:,:,~cc].mean(-1),same_acc=tail[:,:,cc].mean(-1),flip=switched.mean(-1),common_acc=pref[:,:,:64].mean(-1))
        assert np.isfinite(risk).all()
        for j,(tag,qk,v) in enumerate(spec):
            item=dict(seed=s,tag=tag,qk=qk,v=v)
            for side in ['fit','hold']:
                u=data[side][:,j];mx=u[:,1:].max(1);avg=u[:,1:].mean(1)
                guard=np.maximum.accumulate(u[:,0])<=.001
                for e in [.1,.08,.06,.05,.04,.03,.02,.01,.006,.005]:
                    for w in [1,100]:
                        i=first(guard&(mx<=e),w)
                        gates.append(dict(**item,split=side,eps=e,w=w,start=i,confirm=i+w-1 if i>=0 else -1,public=bool(guard[-1])))
                r=dict(**item,split=side,rc=u[:,0].max(),guard=bool(guard[-1]),start_worst=mx[0],start_mean=avg[0],
                    worst=mx[-100:].mean(),mean=avg[-100:].mean(),minimal=mx.min(),minimal100=np.convolve(mx,np.ones(100)/100,'valid').min(),
                    worst_sd=mx[-100:].std(),ignore=u[-100:,1:5].mean(),joint=u[-100:,5:9].mean(),lastworst=mx[-1],lastmax=int(np.argmax(u[-1,1:])+1))
                if side=='hold':
                    for k,z0 in md.items():r[k]=z0[-100:,j].mean()
                else:
                    for k in md:r[k]=''
                conditions.append(r)
                for b in range(9):
                    detail.append(dict(**item,split=side,group=b,init=u[0,b],last100=u[-100:,b].mean(),final=u[-1,b]))
            for a in range(0,601,5):
                val=data['hold'][a,j]
                curves.append(dict(**item,step=a,public=val[0],mean=val[1:].mean(),worst=val[1:].max(),fit=data['fit'][a,j,1:].max(),**{k:raw[a,j] for k,raw in md.items()}))
    for stem,seq in [('conditions',conditions),('gates',gates),('paths',curves),('per_group',detail)]:fcsv(out/(stem+'.csv'),seq)
    summaries=[];rates=[]
    for phase in ['fit','hold']:
        for tag,*_ in spec:
            obs=[r for r in conditions if r['tag']==tag and r['split']==phase]
            assert len(obs)==9
            vals=obs[1:]
            row=dict(tag=tag,split=phase,n=len(vals),guard=sum(int(r['guard']) for r in vals),guard_E=obs[0]['guard'])
            for word in ['rc','start_mean','start_worst','worst','mean','minimal','minimal100','ignore','joint','same_color','opp_color','opp_acc','same_acc','flip','common_acc']:
                if obs[0][word]=='':continue
                a=np.array([v[word] for v in vals])
                row[word]=a.mean();row[word+'_min']=a.min();row[word+'_max']=a.max()
                row[word+'_E']=obs[0][word]
            summaries.append(row)
            for eps in [.1,.08,.06,.05,.04,.03,.02,.01,.006,.005]:
                for w in [1,100]:
                    a=[r for r in gates if r['tag']==tag and r['eps']==eps and r['w']==w and r['split']==phase]
                    times=[r['start'] for r in a[1:]];assert len(times)==8 and a[0]['seed']==0
                    rates.append(dict(tag=tag,split=phase,w=w,eps=eps,n=8,passed=sum(x>=0 for x in times),
                         median=np.median(times) if min(times)>=0 else '',expectation=a[0]['start']))
    # Union fields because fit has no explicit color-flip diagnostic.
    keys=max(summaries,key=len).keys()
    fcsv(out/'summary.csv',[{k:z.get(k,'') for k in keys} for z in summaries]);fcsv(out/'rates.csv',rates)
    dump(out/'audit.json',dict(maxerror=max(maxima),n=done['seeds'],true_probability=True,guard='all steps from zero'))
    for z0 in summaries:
        if z0['split']=='hold':print(z0['tag'],z0['guard'],*[round(z0[k],4) for k in ('worst','worst_E','mean','flip')])
if __name__=='__main__':
    out=WORK/sys.argv[2];out.mkdir()
    run(WORK/sys.argv[1],out)
