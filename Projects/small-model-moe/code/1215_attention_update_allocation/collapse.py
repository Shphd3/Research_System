"""Native Qwen3-0.6B O projection: test whether the trained route still matters at inference."""
import os,time,json,math
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from qwen import Model,load_doc,portion
from real import dump
from split import dense_gates,delta

def read(p):return json.loads(p.read_text())
@torch.no_grad()
def sparse(z,p,D):
    # No probing of alternatives. Each row contributes its two selected scores.
    shape=(*z.shape[:-1],D.size(1))
    z=z.flatten(0,1)
    p=p.flatten(0,1)
    out=z.new_zeros((len(z),D.size(1)))
    count=(p>0).sum(-1)
    assert torch.isfinite(p).all() and (p>=0).all() and (count>=1).all() and (count<=2).all()
    assert float((p.sum(-1)-1).abs().max())<2.e-6
    for e in range(4):
        i=p[:,e].nonzero().flatten()
        out.index_add_(0,i,(z.index_select(0,i)@D[e].T)*p[i,e,None])
    return out.reshape(shape)

def gates(x,g):
    return dense_gates(F.linear(F.layer_norm(x,(x.size(-1),)),g))

@torch.no_grad()
def prepare(m,train,G):
    sums=torch.zeros(len(G),4,dtype=torch.float64,device=m.device)
    pos=torch.zeros((len(G),64,4),dtype=torch.float64,device=m.device)
    n=0
    for i in range(0,len(train['h']),16):
        z=portion(train,i,i+16)
        h=z['h']
        p,rot=m.rot(h)
        hook=m.block.register_forward_pre_hook(lambda mod,args:cache.update(x=args[0]))
        cache={}
        try:m.run_layers(h,[m.layers[m.i]],p,rot)
        finally:hook.remove()
        x=cache['x']
        for j,g in enumerate(G):
            share=gates(x,g).double()
            sums[j]+=share.sum((0,1))
            pos[j]+=share.sum(0)
        n+=x.shape[0]*x.shape[1]
    assert torch.allclose(sums.sum(1),sums.new_tensor(float(n)).expand(len(G)),rtol=1.e-6)
    return (sums/n).float(),(pos/(n/64)).float()

@torch.no_grad()
def execute(m,val,state,mix,pos,mode):
    d=state['D']
    g=state['gate']
    w=state['shared']
    proj=None if d.size(2)==w.size(1)else state['v']
    if mode in ['uniform','merged']:
        bank=d.mean(0)if mode=='uniform'else torch.einsum('e,eoi->oi',mix,d)
        w=w+(bank if proj is None else bank@proj.T)
    def hook(layer,args,y):
        x=args[0]
        y=y+F.linear(x,w)
        if mode in ('off','uniform','merged'):return y
        z=x if proj is None else x@proj
        q=gates(x,g)
        if mode=='sparse':return y+sparse(z,q,d)
        if mode=='position':q=pos.expand_as(q)
        if mode.startswith('shift'):q=q.roll(int(mode[5:]),dims=0)
        return y+delta(z,d,q)
    handle=m.block.register_forward_hook(hook)
    try:
        rows=[m.loss(portion(val,i,i+8))[0]for i in range(0,len(val['h']),8)]
        ce=torch.cat(rows).double()
        assert ce.isfinite().all()
    finally:handle.remove()
    return ce

def examine(m,p,train,val,plans,device):
    states=[]
    t=time.monotonic()
    for plan in plans:
        z=torch.load(p/plan/'final.pt',weights_only=True,map_location=device)
        assert z['step']==128 and z['tokens']==65536
        states.append({k:z[k]for k in ('D','shared','v','gate')})
        del z
    mixtures,position=prepare(m,train,[z['gate']for z in states])
    saved={}
    stats=[]
    for j,(plan,state)in enumerate(zip(plans,states)):
        rec=dict(arm=plan,means=mixtures[j].tolist())
        origin=np.load(p/plan/'eval.npy')
        for mode in ['original','off','merged','uniform','position','shift1','shift3','shift5','shift7','sparse']:
            cur=execute(m,val,state,mixtures[j],position[j],mode)
            x=cur.cpu().numpy()
            if mode in ['original','sparse']:
                rec[mode+'_max']=float(np.max(np.abs(x-origin)))
                assert rec[mode+'_max']<.0005,rec
            saved[plan+'__'+mode]=x
            rec[mode]=float(x.mean())
        stats.append(rec)
        print(plan,'native matches',rec['original_max'],rec['sparse_max'],'seconds',round(time.monotonic()-t,2))
    return stats,saved
def work(root,out,rank,stage):
    p=root/os.environ.get('NT_VERSION','ntp-r3')/f'stream{rank}'
    assert (p.parent/'DONE').exists()
    m=Model('o')
    meta=read(p/'manifest.json')
    train,t=load_doc(root,'build',1024,2048+1024*rank)
    val,v=load_doc(root,'replicate',128,128*rank)
    assert t.tolist()==meta['train'] and v.tolist()==meta['validation']
    a=m.data(train)
    b=m.data(val)
    plans=[x.name for x in sorted(p.iterdir())if x.name.startswith(('learned_S_plain','random_S_plain','compact_S_plain','compact_F_plain','compact_T_plain'))]
    assert len(plans)==5
    info,arrays=examine(m,p,a,b,plans,m.device)
    np.savez(out/f'loss{rank}.npz',**arrays)
    dump(out/f'checks{rank}.json',info)
    return dict(plans=plans,tokens=128*64,train_tokens=1024*64)
