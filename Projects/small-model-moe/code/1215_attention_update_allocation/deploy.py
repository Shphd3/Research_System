"""N7. Fixed-input end-to-end timing and equivalence. Do not train or use future labels."""
import os,sys,math,time,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from qwen import Model,load_doc
from native import read,label
from serve import unit,serve,setproj
from calibrate import Scaled
from packed import PackedTop1
from telemetry import write_json

@torch.no_grad()
def rollout(m,ids,adapter,start=56):
    from transformers.cache_utils import DynamicCache
    cache=DynamicCache(config=m.config)
    def part(offset,n):
        x=m.embed[ids[:,offset:offset+n]]
        pos=torch.arange(offset,offset+n,device=x.device).expand(x.size(0),-1)
        st=m.rope(x,pos)
        for layer in m.layers:
            x=layer(x,position_embeddings=st,position_ids=pos,attention_mask=None,past_key_values=cache,cache_position=pos[0])
        return F.linear(m.norm(x[:,-1:,:]),m.embed)
    def now():
        if ids.is_cuda:torch.cuda.synchronize()
        return time.perf_counter()
    t0=now()
    vals=[part(0,start)]
    t1=now()
    for j in range(start,ids.size(1)):vals.append(part(j,1))
    t2=now()
    assert cache.get_seq_length(m.i)==ids.size(1)
    return torch.cat(vals,1),(t1-t0)*1000,(t2-t1)*1000/(ids.size(1)-start)

@torch.no_grad()
def fidelity(m,ids,adapter,ref):
    setproj(m,adapter[0],adapter[1])
    x=m.embed[ids]
    pos,rot=m.rot(x)
    h=m.run_layers(x,m.layers,pos,rot)
    logits=F.linear(m.norm(h[:,55:]),m.embed)
    return dict(cache_max=float((logits-ref).abs().max()),cache_flips=int((logits.argmax(-1)!=ref.argmax(-1)).sum()))

@torch.no_grad()
def perf(m,b,methods,ids,rank,repeat=5):
    out=[];accuracy=[]
    for batch in (1,8):
        x=ids[:batch]
        # Five cyclic orders balance ordinal position. The first round is a warmup.
        names=list(methods)
        keys=np.random.default_rng(rank+batch+135).permutation(names).tolist()
        refs={}
        for j in range(repeat+1):
            for k in (keys[j%len(keys):]+keys[:j%len(keys)]):
                fn=methods[k]
                setproj(m,b,fn)
                logits,pre_ms,ms=rollout(m,x,fn)
                if j==0:
                    refs[k]=logits
                else:
                    out.append(dict(block=b,stream=rank,batch=batch,mode=k,round=j,
                         prefill_ms=pre_ms,step_ms=ms,sequence_ms=pre_ms+ms*8,
                         elements=sum(v.numel()for v in list(fn.parameters())+list(fn.buffers()))))
        for k in keys:
            z=fidelity(m,x,(b,methods[k]),refs[k])
            l=refs[k]
            if k=='pack':
                z.update(pack_logit_diff=float((l-refs['cal1']).abs().max()),pack_argmax_diff=int((l.argmax(-1)!=refs['cal1'].argmax(-1)).sum()))
            accuracy.append(dict(block=b,stream=rank,batch=batch,mode=k,targets=int(l.numel()/l.size(-1)),**z))
    return out,accuracy
def portfolio(W,D,R,g,merge,dense):
    return {'dense':unit(dense),'merge':unit(W+merge),'full':Scaled(W,D,R,2),
            'cal1':Scaled(W,D,R,1,g)if g else unit(W),
            'pack':PackedTop1(W,D,R,g)if g else unit(W)}
@torch.no_grad()
def work(root,out,rank,stage):
    p=root/'serve-r8'/f'stream{rank}'
    assert (p.parent/'DONE').is_file()
    path=root/'repair-r8'/f'stream{rank}'
    rates=read(path/'choice.json')['rates']
    valid,v=load_doc(root,'fresh',256,15360+256*rank)
    assert read(p/'data.json')['test']==list(v)
    m=Model('o')
    val=m.data(valid)
    ids=torch.as_tensor(valid[:8,:64],device=m.device)
    perfrows=[];checks=[];num=[]
    for name,dense,b in [('value','valueDense','v'),('read','dense','o')]:
        layer=getattr(m.att,b+'_proj')
        def load(k):
            obj=torch.load(path/label(k,rates[k])/'final.pt',map_location=m.device,weights_only=True)
            assert obj['step']==256 and obj['rank']==rank and obj['arm']==k
            return obj['state']
        a=load(name)
        z=torch.load(p/(b+'_coeff.pt'),map_location=m.device,weights_only=True)
        g=z['choices']['1']['gain']
        W=layer.weight.detach()+a['W']
        methods=portfolio(W,a['B'],a['gate'],g,z['C'],load(dense)['W']+layer.weight)
        fullref=np.load(p/(b+'_raw.npz'))['cal1']
        ce,selections=serve(m,b,methods['pack'],val)
        dif=np.abs(ce.cpu().numpy()-fullref)
        assert np.isfinite(dif).all()
        np.save(out/f'stream{rank}_{b}.npy',ce.cpu().numpy())
        mismatches=None
        if g:
            # This explicitly checks the chosen index as well as the loss.
            setproj(m,b,layer)
            from serve import data_x
            x=data_x(m,b,val)
            chosen=F.linear(F.layer_norm(x,(x.size(-1),)),a['gate']).argmax(-1)
            mismatches=int(chosen.ne(selections).sum())
        num.append(dict(block=b,stream=rank,gain=g,n=dif.size,mae=dif.mean(),maxerr=dif.max(),route_flips=mismatches,
            admissible=bool(dif.max()<.002 and not mismatches)))
        print('projection',num[-1],flush=True)
        times,meta=perf(m,b,methods,ids,rank)
        perfrows+=times
        checks+=meta
        setproj(m,b,layer)
        write_json(out/f'stream{rank}.json',dict(checks=checks,times=perfrows,error=num))
        print('timings',b,[round(q['step_ms'],4) for q in times[-5:]],flush=True)
    return dict(n=len(perfrows),maxerr=max(a['maxerr']for a in num),cache_max=max(q['cache_max']for q in checks))
if __name__=='__main__':
    from attention_inputs import hide_unavailable_extensions
    hide_unavailable_extensions()
    torch.manual_seed(7)
    m=Model('o',device='cpu')
    valid,_=load_doc(Path(os.environ['ROOT']),'sae_dev',8,2666)
    x=torch.as_tensor(valid[:,:64])
    for b in ('v','o'):
        layer=getattr(m.att,b+'_proj')
        W=layer.weight
        D=torch.randn(4,*W.shape)*.001
        gate=torch.randn(4,W.shape[-1])*.01
        f=portfolio(W,D,gate,1.5,D.mean(0),W)
        for n in [1,7,359]:
            h=torch.randn(1,n,gate.shape[-1])
            assert (f['pack'](h)-f['cal1'](h)).abs().max()<.0001
        # One native cache pass for the production packing path and same token replay.
        setproj(m,b,f['pack'])
        scores=rollout(m,x[:1],f['pack'])[0]
        assert torch.isfinite(scores).all()
        print('cache',b,fidelity(m,x[:1],(b,f['pack']),scores),flush=True)
        setproj(m,b,layer)
