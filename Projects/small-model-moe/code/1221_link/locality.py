"""E. Estimate the value of a local correction over a global correction."""
from pathlib import Path
import os, csv, sys, json
import numpy as np
import torch
import torch.nn.functional as F
from transfer import capture, stage, P, fit, apply, split, load_net
from analyze_a import bootstrap
root=Path(os.environ['OUT'])
def score(net,x,mapper):
    h,e,d,k,v=capture(net,x[:,:-1])
    a,b=split(apply(e,mapper))
    dk,df=split(d)
    def correct(s,t,n,roll=0):
        def mean(y):return y.unflatten(2,(n,P//n)).mean(3)
        return s+(mean(t).roll(roll,2)-mean(s)).repeat_interleave(P//n,2)
    def ce(logits):
        return F.cross_entropy(logits.flatten(0,1),x[:,P+1:].flatten(),reduction='none').view(len(x),16)
    r={'native':ce(net(x[:,:-1])[:,P:])}
    modes={'replay':(dk,df),'S':(a,b),'F1':(a,correct(b,df,1)),'F4':(a,correct(b,df,4)),
           'moveF4':(a,correct(b,df,4,1)),'K8':(correct(a,dk,8),b),
           'F8':(a,correct(b,df,8)),'KF4':(correct(a,dk,4),correct(b,df,4)),
           'K128':(dk,b),'F128':(a,df)}
    for name,(key,value) in modes.items():
        kn=torch.cat((key,k[:,:,P:]),2)
        vn=v.clone();vn[:,:,:P,net.dh:]=value
        hh=h.copy()
        for t in range(6,10):
            hh.append(stage(net,hh,kn,vn,t)[0])
        r[name]=ce(net.head(net.nf(hh[-1])))
    assert (r['native']-r['replay']).abs().max()<.001
    return list(r),torch.stack(list(r.values()),dim=1).cpu().numpy()

@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True);torch.manual_seed(122121)
    td=Path(os.environ['TD'])
    def get(name,i,j):
        x=torch.as_tensor(np.load(td/(name+'_384.npy'))[i:j,:145].astype('int64'),device='cuda')
        hashes=[json.loads(z)['sha256'] for z in open(td/(name+'.jsonl'))][i:j]
        return x,hashes
    train,ta=get('fit',0,256);old,oa=get('test',256,512);test,ha=get('test',512,768)
    assert len(set(ta+oa+ha))==torch.unique(torch.cat((train,old,test))[:,:P],dim=0).size(0)==768
    for arm in ('full','latest'):
        path=root/f'local_{arm}.npz'
        assert not path.exists()
        net=load_net(Path(os.environ['W'])/('run_'+arm)/'weights_030518.pt')
        assert net.hkv==4 and net.dh==128 and net.checkpoint_step==30518
        train_h=[capture(net,x[:,:P])[1:3] for x in train.split(32)]
        mapper=fit(*(torch.cat(p) for p in zip(*train_h)))
        parts=[]
        for x in test.split(32):
            labels,z=score(net,x,mapper)
            assert np.isfinite(z).all()
            parts.append(z)
        y=np.concatenate(parts)
        print(arm,y.shape,'max replay error',abs(y[:,0]-y[:,1]).max(),flush=True)
        np.savez(path,names=labels,nll=y,ids=ha,rows=test.cpu().numpy())

def stats(out):
    weights=bootstrap(256)
    with (out/'locality.csv').open('w') as f:
        wr=csv.writer(f);wr.writerow(['arm','contrast','mean','lo','hi'])
        for arm in ('full','latest'):
            z=np.load(root/f'local_{arm}.npz')
            x=dict(zip(z['names'],z['nll'].astype(float).mean(-1).T))
            y={s:m-x['native'] for s,m in x.items()}
            for l,r in [('S','F1'),('S','F4'),('F1','F4'),('moveF4','F4'),('K8','F8'),('KF4','F8'),('F4','F8'),('S','K128'),('S','F128')]:
                y[l+'-'+r]=x[l]-x[r]
            m=np.stack(list(y.values()),-1)
            line=np.vstack((m.mean(0),np.percentile(weights@m,[2.5,97.5],axis=0)))
            for name,vals in zip(y,line.T):
                wr.writerow([arm,name,*vals])
                print(arm,name,*[round(val,6) for val in vals])
if __name__=='__main__':
    if sys.argv[1]=='run':run()
    stats(Path(sys.argv[2]))
