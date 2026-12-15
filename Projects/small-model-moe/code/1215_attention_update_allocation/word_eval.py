"""N8. Ex post N3 candidate. No new tuning, no extra backward passes."""
from pathlib import Path
import os,time,math,json
import numpy as np,torch
from torch.nn import functional as F
from qwen import Model,load_doc,portion
from native import label,read,pick_inputs
from serve import unit,setproj,parts
from deploy import rollout
from calibrate import Scaled
from telemetry import write_json
from local_write import PrefixWrite

def add(m,fn):
    old=m.att.o_proj
    setproj(m,'o',fn)
    h=None
    if isinstance(fn,PrefixWrite):
        fn.reset()
        h=m.layers[m.i].input_layernorm.register_forward_hook(fn.capture)
    def done():
        if h is not None:h.remove()
        setproj(m,'o',old)
    return done
def start(fn):
    if isinstance(fn,PrefixWrite):fn.reset()
@torch.no_grad()
def run(m,fn,batch):
    done=add(m,fn)
    try:
        buf=[]
        for h in parts(batch):
            start(fn)
            buf.append(m.loss(h)[0].double())
        v=torch.cat(buf)
        assert v.isfinite().all()
        return v.cpu().numpy()
    finally:done()
@torch.no_grad()
def cache(m,fn,ids):
    from transformers.cache_utils import DynamicCache
    done=add(m,fn)
    try:
        x=m.embed[ids]
        pos,rot=m.rot(x)
        orig=F.linear(m.norm(m.run_layers(x,m.layers,pos,rot)),m.embed)
        direct=fn.record.clone()
        rows=[];keys=[]
        start(fn)
        state=DynamicCache(config=m.config)
        for j in range(ids.size(1)):
            z=x[:,j:j+1];r=pos[:,j:j+1]
            st=m.rope(z,r)
            for layer in m.layers:
                z=layer(z,position_embeddings=st,position_ids=r,attention_mask=None,past_key_values=state,cache_position=r[0])
            rows.append(z)
            keys.append(fn.record.clone())
        y=F.linear(m.norm(torch.cat(rows,1)),m.embed)
        assert fn.prev.shape==(len(ids),1,4) and fn.n==ids.size(1)==state.get_seq_length(m.i)
        return dict(targets=ids.numel(),maxlogit=float((y-orig).abs().max()),
             switches=int((torch.cat(keys,1)!=direct).any(-1).sum()),wrong=int((y.argmax(-1)!=orig.argmax(-1)).sum()))
    finally:done()
def timing(m,methods,ids,rank):
    records=[]
    for n in [1,8]:
        order=np.random.default_rng(1812+n+rank).permutation(list(methods)).tolist()
        for rep in range(6):
            for k in order[rep%len(order):]+order[:rep%len(order)]:
                a=methods[k]
                done=add(m,a)
                try:
                    _,pre,step=rollout(m,ids[:n],a)
                finally:done()
                if rep:records.append(dict(rank=rank,batch=n,round=rep,arm=k,pre_ms=pre,step_ms=step,seq_ms=pre+step*8))
    return records
@torch.no_grad()
def work(root,out,rank,stage):
    d=root/'repair-r8'/f'stream{rank}'
    p=root/'serve-r8'/f'stream{rank}'
    assert (p.parent/'DONE').exists()
    rates=read(d/'choice.json')['rates']
    def load(k):
        file=d/label(k,rates[k])/'final.pt'
        ck=torch.load(file,map_location='cuda',weights_only=True)
        assert ck['step']==256 and ck['rank']==rank and ck['arm']==k
        return ck['state']
    m=Model('o')
    W=m.att.o_proj.weight.detach()
    a=load('wordCal');b=load('read')
    assert set(a)=={'W','A','B','gate','M'}
    methods=dict(wordCal=PrefixWrite(W,a),prefix=PrefixWrite(W,load('prefix')),prefixCal=PrefixWrite(W,load('prefixCal')),
                read=Scaled(W+b['W'],b['B'],b['gate'],2),dense=unit(W+load('dense')['W']))
    _,_,old,vold=pick_inputs(root,rank,False)
    assert list(vold)==read(d/'manifest.json')['validation']
    batch=m.data(old)
    reprodu={}
    for k,fn in methods.items():
        y=run(m,fn,batch)
        before=np.load(d/label(k,rates[k])/'eval.npy')
        reprodu[k]=float(np.abs(y-before).max())
    print('N3 replay max',rank,reprodu,flush=True)
    new,v=load_doc(root,'fresh',256,15360+256*rank)
    assert list(v)==read(p/'data.json')['test']
    batch=m.data(new)
    output={}
    for k,fn in {**methods,**{v:PrefixWrite(W,a,v)for v in ('skip','uniform','no_mod','roll_mod','mean_mod','roll_gate')}}.items():
        output[k]=run(m,fn,batch)
        print('new',rank,k,output[k].mean(),flush=True)
    np.savez(out/f'stream{rank}.npz',**output)
    n5=np.load(p/'o_raw.npz')
    extra={k:float(np.abs(output[k]-n5['full'if k=='read'else k]).max())for k in ('dense','read')}
    ids=torch.as_tensor(new[:8,:64],device=m.device)
    checked={k:cache(m,methods[k],ids[:2])for k in ('wordCal','prefix','prefixCal')}
    print('checks',rank,checked,extra,flush=True)
    times=timing(m,methods,ids,rank)
    write_json(out/f'stream{rank}.json',dict(control_max=extra,replay_max=reprodu,cached=checked,times=times))
    return dict(n=len(times),conditions=len(output),errors=max(reprodu.values()),targets=256*64)
if __name__=='__main__':
    from attention_inputs import hide_unavailable_extensions
    hide_unavailable_extensions()
    torch.manual_seed(231)
    m=Model('o',device='cpu')
    d=Path(os.environ['ROOT'])/'repair-r8/stream0'
    lr=read(d/'choice.json')['rates']['wordCal']
    a=torch.load(d/label('wordCal',lr)/'final.pt',map_location='cpu',weights_only=True)['state']
    y=PrefixWrite(m.W,a)
    _,_,old,_=pick_inputs(Path(os.environ['ROOT']),0,False)
    real=run(m,y,m.data(old[:8]))
    before=np.load(d/label('wordCal',lr)/'eval.npy')[:8]
    print('cpu old max',np.abs(real-before).max(),flush=True)
    ids=torch.as_tensor(old[:1,:64])
    print('cpu cache',cache(m,y,ids),flush=True)
