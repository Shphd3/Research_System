"""Frozen block-mean transfer, identical receiver for all interventions."""
from pathlib import Path
import os,json,sys,time
import numpy as np
import torch
from transfer import load_net,capture,stage,apply,fit,split,mean,flat
from panel import rows,labels,root
keys=[s+'_'+p for s in ['near','other','sibling'] for p in ['same','away']]
@torch.inference_mode()
def run(arm):
    out=root/(arm+'.npz')
    assert not out.exists()
    net=load_net(Path(os.environ['W'])/('run_'+arm)/'weights_030518.pt')
    assert (set(net.ref_set)-{0})=={1,2,4,6}
    assert net.checkpoint_step==30518 and net.dh==128 and net.hkv==4
    print(arm,net.ref_set,net.arm)
    train=torch.as_tensor(np.load(Path(os.environ['TD'])/'fit_384.npy')[:256,:128].astype('int64'),device='cuda')
    cal=[capture(net,x)[1:3] for x in train.split(32)]
    mapping=fit(*(torch.cat(u) for u in zip(*cal)))
    x=torch.tensor([r['ids'] for r in rows],device='cuda')
    assert torch.unique(torch.cat([train,x[:,:128]]),dim=0).size(0)==768
    def score(logits):
        return torch.cat([logits[:,labels],torch.logsumexp(logits,dim=1,keepdim=True)],1)
    all_scores=[];norms=[];means=[];maxerr=0.;amp_error=0.
    for start in range(0,len(rows),64):
        items=rows[start:start+64];xx=x[start:start+64]
        idx=torch.tensor([[r[a]-start for a in keys] for r in items],device='cuda')
        assert idx.min()>=0 and idx.max()<64
        p=torch.tensor([r['p'] for r in items],device='cuda')
        mask=(torch.arange(128,device='cuda')[None,None,:,None]//32==p[:,None,None,None])
        ref=score(net(xx)[:,-1])
        h,e,d,k,v=capture(net,xx)
        sk,sf=split(apply(e,mapping));dk,df=split(d)
        assert (k[:,:,:128]-dk).abs().max()==0 and (df-v[:,:,:128,net.dh:]).abs().max()==0
        def read(key,value):
            kn=torch.cat([key,k[:,:,128:]],2)
            vn=v.clone();vn[:,:,:128,net.dh:]=value
            hh=h.copy()
            for t in range(6,10):hh.append(stage(net,hh,kn,vn,t)[0])
            return score(net.head(net.nf(hh[-1][:,-1])))
        replay=read(dk,df)
        maxerr=max(maxerr,(ref-replay).abs().max().item())
        assert maxerr<.001,maxerr
        f4=sf+flat(mean(df)-mean(sf))
        f1=sf+(df-sf).mean(2,keepdim=True)
        assert (mean(f4)-mean(df)).abs().max()<1e-5
        m=(df*mask).sum(2)/32
        delta=m[idx]-m[:,None]
        lens=delta.norm(dim=-1,keepdim=True)
        assert lens.min()>0
        scaled=delta*(lens.amin(1,keepdim=True)/lens)
        amp_error=max(amp_error,(scaled.norm(dim=-1)-lens.squeeze(-1).amin(1,keepdim=True)).abs().max().item())
        assert amp_error<1e-5
        res=dict(native=ref,replay=replay,S=read(sk,sf),F1=read(sk,f1),F4=read(sk,f4),F128=read(sk,df))
        for condition,kk,ff in [('est',sk,f4),('true',dk,df)]:
            for scale,dd in [('raw',delta),('equal',scaled)]:
                for j,key in enumerate(keys):
                    vv=ff+mask*dd[:,j,:,None,:]
                    if scale=='raw':
                        assert ((vv*mask).sum(2)/32-m[idx[:,j]]).abs().max()<1e-5
                    res[condition+'_'+scale+'_'+key]=read(kk,vv)
        result=torch.stack(list(res.values()),1)
        assert result.isfinite().all()
        all_scores.append(result.cpu().numpy());norms.append(lens.squeeze(-1).cpu().numpy());means.append(m.cpu().numpy())
        print(arm,start+64,'max native error',maxerr,'norm error',amp_error,flush=True)
    np.savez_compressed(out,score=np.concatenate(all_scores),names=list(res),means=np.concatenate(means),dist=np.concatenate(norms),donors=keys,labels=labels)
if __name__=='__main__':
    torch.manual_seed(122104);torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
    assert [json.loads(s) for s in (root/'panel.jsonl').read_text().splitlines()]==rows
    for arm in sys.argv[1:]:run(arm)
