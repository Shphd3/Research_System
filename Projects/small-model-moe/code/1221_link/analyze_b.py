from pathlib import Path
import json,sys
from tokenizers import Tokenizer
import numpy as np
from analyze_a import bootstrap
from panel import ITEMS
root,dest=map(Path,sys.argv[1:3])
r=[json.loads(l) for l in open(root/'relations.jsonl')]
assert len(r)==20480
labels=np.array([x['target'] for x in r]).reshape(2,320,32)
answer=np.array([x['ans'] for x in r]).reshape(2,320,32)
idx=np.array([x['labels'] for x in r]).reshape(2,320,32,2)
lookup={idx[s,g,i,answer[s,g,i]]:labels[s,g,i] for s,g,i in np.ndindex(2,320,32)}
assert len(lookup)==len(ITEMS)
choices=np.vectorize(lookup.__getitem__)(idx)
assert np.all(np.take_along_axis(choices,answer[...,None],axis=-1)[...,0]==labels)
W=bootstrap(128,122122)
def summary(vals):
    x=np.asarray(vals).reshape((128,-1)).mean(1)
    lo,hi=np.percentile(W@x,[2.5,97.5])
    return [float(x.mean()),float(lo),float(hi)]
def view(x):
    return '%.6f [%.6f,%.6f]'%tuple(x)
def probe(h,y,t):
    nf=h.shape[-1];h=h.astype('float64');t=t.astype('float64')
    m=h.mean(0);sd=h.std(0).clip(1e-7)
    x=(h-m)/sd;z=(t-m)/sd
    y=np.eye(len(ITEMS))[y]
    gram=x.T@x+np.eye(nf)*0.01*len(x)
    order=np.random.default_rng(122122).permutation(len(x))
    beta=np.linalg.solve(gram,x.T@np.concatenate((y,y[order]),axis=1))
    return (z@beta).reshape(len(z),2,-1)+y.mean(0)
result={}
for arm in ['full','latest']:
 files=[np.load(root/f'b_{arm}_{s}.npz') for s in [0,1]]
 hs=[d['h'] for d in files]
 for s,d in enumerate(files):
    name=f'{arm}{s}';rec={};result[name]=rec
    v=d['y'].astype(float).reshape(128,32,8,3)
    assert np.abs(v[:,:,0]-v[:,:,-1]).max()<0.001
    g=(2*answer[s,192:]-1)
    diff=v[...,1]-v[...,0]
    margin=diff*g[...,None]
    single=d['single'].astype(float).reshape(128,4,3)
    ix=[i for i in range(16) if i&5==0]
    rec['single']=summary((single[...,1]-single[...,0])*g[:,ix]>0)
    print(name,'single',view(rec['single']))
    test=hs[s][192*32:]
    ys=labels[1-s,:192].reshape(-1)
    train=hs[1-s][:192*32]
    opts=choices[s,192:].reshape(-1,2)
    scores=[]
    for i in range(10):
        cv=probe(train[:,i],ys,test[:,i])
        pred=np.take_along_axis(cv,opts[:,None,:],axis=2)
        scores.append((np.diff(pred,axis=-1)[:,:,0].reshape(128,32,2)*g[...,None])>0)
    hits=np.stack(scores,2).reshape(128,2,16,10,2)
    rec['probe']={str(k+1):[[summary(hits[:,k,:,i,z]) for i in range(10)] for z in [0,1]] for k in [0,1]}
    gains=hits[:,:,:,8,0].astype(float)-hits[:,:,:,6,0]
    rec['R']=summary(gains[:,1]-gains[:,0])
    for k in [0,1]:
        pos=slice(16*k,16*k+16);u=margin[:,pos];m=u[:,:,-1]
        sub={};rec[str(k+1)]=sub
        sub['acc']=summary(m>0);sub['J']=summary(m)
        sub['ties']=int((m==0).sum())
        for flag,bit in [('a',4),('b',2),('u',1)]:
            ids=np.array([i for i in range(16) if not i&bit])
            sub['both_'+flag]=summary((m[:,ids]>0)&(m[:,ids^bit]>0))
        sub['P']=summary(u[:,:,3]-u[:,:,1])
        sub['P_b']=summary(u[:,:,3]-u[:,:,2])
        sub['pass']=min(sub[t][1] for t in (['acc','both_b','both_a'] if k else ['acc','both_b']))>.5
        print(' k',k+1,'acc',view(sub['acc']),'b',view(sub['both_b']),'a',view(sub['both_a']),'J',view(sub['J']),'P',view(sub['P']),'pass',sub['pass'])
        print('probe% 0..9', [round(q[0]*100,2) for q in rec['probe'][str(k+1)][0]])
    print('R',view(rec['R']))
    for c in [4,5,6]:
        delta=(v[:,:,c,2]-v[:,:,0,2]).reshape(128,2,16)
        quality=(margin[:,:,0]-margin[:,:,c]).reshape(128,2,16)
        sub=dict(D1=summary(delta[:,0]),D2=summary(delta[:,1]),I=summary(delta[:,1]-delta[:,0]),J_lost1=summary(quality[:,0]),J_lost2=summary(quality[:,1]))
        accept=abs(margin[:,:16,-1]-margin[:,16:,-1])<=0.5
        count=accept.sum(-1);gap=((delta[:,1]-delta[:,0])*accept).sum(-1)
        den=W@count
        sub['matched']=int(accept.sum());sub['ng']=int((count>0).sum())
        if np.all(den>0):
            sub['Im']=[float(gap.sum()/count.sum()),*map(float,np.percentile((W@gap)/den,[2.5,97.5]))]
        rec[d['methods'][c]]=sub
        if c==4:print('I',view(sub['I']),'Im',view(sub.get('Im',[0,0,0])),'D1 D2',sub['D1'][0],sub['D2'][0])
(dest/'b_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
