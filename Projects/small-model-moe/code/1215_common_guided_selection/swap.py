"""Test H3 without masking any candidate or changing the residual path."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from readout import POS,dataset,fourth_cache,last_logits

def features(model,x):
    ms,qs=[],[]
    for batch in x.split(256):
        _,states=model(batch,True)
        ms.append(states[3][:,-1]-states[2][:,-1])
        qs.append(fourth_cache(model,states)[3])
    return torch.cat(ms),torch.cat(qs)

def centers(values,labels,n):
    return torch.stack([values[labels==i].mean(0) for i in range(n)])

def closer(q,a,b):
    return ((q-a).square().sum(-1)<(q-b).square().sum(-1))

@torch.no_grad()
def swap(model,panels,device,seed):
    model.eval()
    c1,c2,d=[dataset(panels[key],device) for key in ('c1','c2','rare')]
    m,_=features(model,c1['x'])
    _,q=features(model,c2['x'])
    mean=centers(m,c1['branch'],8)
    diff=mean[1::2]-mean[0::2]
    norms=diff.norm(dim=1)
    unit=F.normalize(diff,dim=1)
    mu=(mean*unit.repeat_interleave(2,dim=0)).sum(1)
    branch=centers(q,c2['branch'],8)
    item=centers(q,c2['obj'],16)
    g=torch.Generator(device=device).manual_seed(300000+seed)
    rows=[]
    for i in range(0,len(d['x']),128):
        chunk={k:v[i:i+128] for k,v in d.items()}
        x,b=chunk['x'],chunk['branch']
        obj,other=chunk['obj'],chunk['other']
        new=chunk['opposite']
        j=torch.arange(len(x),device=device)
        original,states=model(x,True)
        cache=fourth_cache(model,states)
        h,k,v,q0=cache
        delta=h-states[2][:,-1]
        u=unit[b//2]
        val=(delta*u).sum(1)
        change=(mu[b^1]-val)[:,None]*u
        same=(mu[b]-val)[:,None]*u
        noise=F.normalize(torch.randn(len(x),32,96,device=device,generator=g),dim=-1)
        noise=noise*change.norm(dim=1)[:,None,None]
        assert torch.allclose(noise.norm(dim=-1),change.norm(dim=-1)[:,None],rtol=1.e-5,atol=1.e-6)
        changes=torch.cat([torch.zeros_like(h)[:,None],change[:,None],same[:,None],noise],dim=1)
        block=model.layers()[-1]
        qs=block.w_q(block.ln_a(h[:,None]+changes))
        # No changes are written to h, k, v or any of the pre-existing records.
        s,logits=last_logits(model,cache,q=qs)
        positions=s.argmax(-1)
        assert torch.allclose(original,logits[:,0],atol=1.e-5,rtol=0)
        assert torch.equal(original.argmax(-1),logits[:,0].argmax(-1))
        assert torch.equal(positions[:,0],last_logits(model,cache)[0][:,0].argmax(-1))
        assert torch.equal(h,states[3][:,-1])
        original_pos=positions[:,0]
        switch=(positions==new[:,None])&(original_pos[:,None]!=new[:,None])
        lp=logits.log_softmax(-1)
        intended=x[:,POS][j,new]
        preference=lp[j,:,intended]-lp[j,:,chunk['y']]
        changed=positions[:,1]
        q1=qs[:,1]
        # Pairs differ only in the alias at question position 40.
        assert (chunk['target'][j^4]==new).all()
        info={key:chunk[key] for key in ('branch','obj','alias','template','table','target','opposite','y')}
        info.update(orig=original_pos,changed=changed,distance=change.norm(dim=-1),new_code=intended,
                    swap=switch[:,1],rand=switch[:,3:].float().mean(-1),same=switch[:,2],
                    decoded_orig=closer(q0,branch[b],branch[b^1]),
                    decoded_swap=closer(q1,branch[b^1],branch[b]),
                    item_orig=closer(q0,item[obj],item[other]),item_swap=closer(q1,item[obj],item[other]),
                    orig_target=original_pos==new,newtext_target=original_pos[j^4]==new,
                    wrong_item=(changed!=new)&(changed!=chunk['target']),
                    wrong_item_switch=(changed!=new)&(changed!=chunk['target'])&(changed!=original_pos),
                    preference=preference[:,0],preference_after=preference[:,1],
                    preference_random=preference[:,3:].mean(1),pred=original.argmax(1),pred_new=logits[:,1].argmax(1))
        for r in range(32):
            info[f'random_row{r}']=positions[:,r+3]
        rows.append(pd.DataFrame({key:v.cpu().numpy() for key,v in info.items()}))
    frame=pd.concat(rows,ignore_index=True)
    assert np.isfinite(frame.to_numpy(dtype=float)).all()
    stats={key:float(frame[key].mean()) for key in ('swap','rand','same','decoded_orig','decoded_swap',
          'item_orig','item_swap','orig_target','newtext_target','wrong_item','wrong_item_switch')}
    stats.update(n=len(frame),norms=norms.cpu().tolist(),d3=stats['swap']-stats['rand'],
                 orig_text_delta=stats['newtext_target']-stats['orig_target'],
                 pref_delta=float((frame.preference_after-frame.preference).mean()),
                 pref_random=float((frame.preference_random-frame.preference).mean()),
                 directions=[float((v['swap'].astype(float)-v['rand']).mean())
                             for _,v in frame.groupby(frame.branch%2)])
    stats['qualified']=bool((norms>0).all() and min(stats[k] for k in
        ('decoded_orig','decoded_swap','item_orig'))>=.8 and stats['item_orig']-stats['item_swap']<=.02
        and stats['orig_text_delta']>=.10)
    return frame,stats

