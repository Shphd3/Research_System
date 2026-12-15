"""Read-only gradient decomposition at the identical mixed checkpoint."""
import csv
import numpy as np
import torch
from torch.nn import functional as F
from world import ANSWER,WARM,MIX
from split import DEFS, partition
from telemetry import write_json


def region(k):
    return slice(ANSWER if k in 'qo' else 5,ANSWER+1)


def gradients(m,w):
    captures={}
    def monitor(k):
        def hook(layer,args,y):
            captures[k]=(args[0],y)
        return hook
    layers={k:getattr(m.layers[1],k) for k in 'qkvo'}
    handles=[layer.register_forward_hook(monitor(k)) for k,layer in layers.items()]
    ids=w.bank.reshape(192,4,15)[:,:3].reshape(-1,15)
    net=m(ids[:,:-1])
    losses=F.cross_entropy(net[:,ANSWER],ids[:,ANSWER+1],reduction='none')
    outputs=[captures[k][1] for k in layers]
    delta=torch.autograd.grad(losses.sum(),outputs,retain_graph=True)
    direct=torch.autograd.grad(losses.sum(),[p.weight for p in layers.values()])
    for h in handles:
        h.remove()
    result={}
    checks={}
    for k,d,ref in zip(layers,delta,direct):
        x=captures[k][0].detach()
        outer=d.double().transpose(1,2)@x.double()
        err=float((outer.sum(0)-ref).abs().max()/ref.abs().max().clamp_min(1))
        assert err<1e-5,(k,err)
        checks[k]=err
        s=region(k)
        result[k]=d[:,s].double().transpose(1,2)@x[:,s].double()
    return result,losses.detach().reshape(192,3),checks


def source_weights(w):
    rng=np.random.default_rng(w.seed+7845)
    coef=np.zeros((9,len(w.rare),192))
    for j,z in enumerate(w.rare):
        same=w.reg[w.reg%16==z%16]
        assert len(same)
        coef[0,j,same]=1/len(same)
        for d in range(1,9):
            ids=[rng.choice(w.reg[(w.reg//16==x//16)&(w.reg%16!=z%16)&
                                  (w.reg%16!=w.answers[z])]) for x in same]
            coef[d,j,ids]=1/len(same)
    return torch.as_tensor(coef,device=w.device)


@torch.no_grad()
def intervention(m,w,k,sources,base):
    # One independent, norm-matched matrix per target, repeated over paraphrases.
    layer=getattr(m.layers[1],k)
    s=region(k)
    ids=w.bank.reshape(192,4,15)[w.rare_t,:3].reshape(-1,15)
    changes=[]
    for g in sources:
        step=g.float().repeat_interleave(3,0)
        def change(module,args,y):
            z=y.clone()
            z[:,s]-=torch.bmm(args[0][:,s],step.transpose(1,2))
            return z
        handle=layer.register_forward_hook(change)
        try:
            y=m(ids[:,:-1])
            loss=F.cross_entropy(y[:,ANSWER],ids[:,ANSWER+1],reduction='none').reshape(-1,3)
            changes.append((loss-base[w.rare_t]).mean(1))
        finally:
            handle.remove()
    return torch.stack(changes)


def energy(x):
    return (x*x).sum((-1,-2))


@torch.no_grad()
def metrics(g,w,coef):
    # Average over the three wordings for each combination. Keep exposure counts
    # separate. Batch noise uses the actual sentence and template stream.
    mean=g.view(192,3,96,96).mean(1)
    target=mean[w.rare_t]
    source=(coef@mean.flatten(1)).reshape(9,-1,96,96)
    self_g=g.view(192,3,96,96)[w.rare_t]
    paraphrase=-(self_g*(3*target[:,None]-self_g)).sum((1,2,3))/6
    pair=-target.flatten(1)@g.flatten(1).T
    batch=w.stream[WARM+MIX:]
    ix=(batch//4)*3+batch%4
    disturbance=pair[:,ix].mean(-1)
    return dict(source=source,target=target,signal=-(source*target).sum((-1,-2)),
                noise=disturbance,paraphrase=paraphrase)


def decompose(m,w,dirs,folder):
    raw,base,checks=gradients(m,w)
    coef=source_weights(w)
    peaks=dict(autograd=checks,reconstruction=0.,dot=0.,noise=0.)
    write_json(folder/'directions.json',{k:{'indices':r['indices'],'scores':r['scores']} for k,r in dirs.items()})
    write_json(folder/'sources.json',dict(rare=w.rare.tolist(),weights=coef.cpu().tolist()))
    rows=[]
    for k,g in raw.items():
        whole=metrics(g,w,coef)
        src=energy(whole['source']).sqrt()
        target=energy(whole['target']).sqrt()
        scale=.001/src.clamp_min(1.e-20)
        measured=intervention(m,w,k,whole['source']*scale[...,None,None],base)
        def record(definition,part,res):
            v=res['signal']*scale
            noise=res['noise']
            control=v[1:].mean(0)
            arrays=dict(same=v[0],other=control,extra=v[0]-control,
                        source_share=energy(res['source'][0])/src[0].square().clamp_min(1.e-30),
                        target_share=energy(res['target'])/target.square().clamp_min(1.e-30),
                        raw_same=res['signal'][0],same_other_gap_raw=res['signal'][0]-res['signal'][1:].mean(0),
                        same_reword=res['paraphrase'],batch_mean=noise.mean(-1),
                        batch_sd=noise.std(-1,correction=0),batch_harm=(noise>0).double().mean(-1),
                        batch_cov=((noise-noise.mean(-1,keepdim=True))*
                                   (whole['noise']-whole['noise'].mean(-1,keepdim=True))).mean(-1))
            if part=='ALL':
                arrays.update(measured_same=measured[0],measured_other=measured[1:].mean(0),
                              measured_extra=measured[0]-measured[1:].mean(0))
            data=torch.stack(list(arrays.values()),-1).cpu().numpy()
            assert np.isfinite(data).all()
            for z,r in zip(w.rare,data):
                rows.append(dict(seed=w.seed,cell=int(z),exposures=int(w.exposures[z]),
                                 block=k,definition=definition,part=part,**dict(zip(arrays,r.tolist()))))
        record('ALL','ALL',whole)
        for definition in DEFS:
            u,v=dirs[k]['dirs'][definition]
            # Use the exact selected columns, re-orthonormalized in FP64.
            u=torch.linalg.qr(u.double(),mode='reduced').Q
            v=torch.linalg.qr(v.double(),mode='reduced').Q
            pieces=partition(g,u,v)
            peaks['reconstruction']=max(peaks['reconstruction'],float((sum(pieces)-g).abs().max()))
            accum=[torch.zeros_like(whole[name]) for name in ('signal','noise')]
            for tag,piece in zip('HXZ',pieces):
                res=metrics(piece,w,coef)
                record(definition,tag,res)
                for a,name in zip(accum,('signal','noise')):
                    a.add_(res[name])
            for a,name,key in zip(accum,('signal','noise'),('dot','noise')):
                peaks[key]=max(peaks[key],float((a-whole[name]).abs().max()/whole[name].abs().max().clamp_min(1)))
    assert max(peaks[k] for k in ('reconstruction','dot','noise')) < 1.e-5,peaks
    assert len(rows)==42*4*16
    with (folder/'gradient.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write_json(folder/'checks.json',peaks)
    print('gradient records',w.seed,len(rows),peaks,flush=True)
