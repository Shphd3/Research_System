"""Reconstruct frozen vectors, not token targets. State-count axes for the diagnostic SAE."""
import sys,math,time
import torch
from topk_sae import TopKSAE
from util import HERE, REPO, sha, save, json, np, Path
if not (HERE/'telemetry.py').exists():
    sys.path.insert(1,str(REPO/'Projects/small-model-moe/code/1215_attention_update_allocation'))
from telemetry import save_state

def fingerprint(x):
    import hashlib
    return hashlib.sha256(x.detach().to('cpu').contiguous().numpy().tobytes()).hexdigest()

def verify_events(d,steps,n,additional=False):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ev=EventAccumulator(str(d/'tensorboard')).Reload()
    keys=['states/train_total_loss','states/loss_component/reconstruction_raw',
          'states/loss_component/reconstruction_weighted','progress/optimizer_step',
          'updates/loss_component/reconstruction_raw','updates/loss_component/reconstruction_weighted',
          'updates/learning_rate','progress/states_seen','progress/effective_states_per_update']
    if additional:
        keys.extend(axis+'/loss_component/router_'+suffix for axis in ('states','updates') for suffix in ('raw','weighted'))
    for k in keys:
        v=ev.Scalars(k)
        assert len(v)>0 and v[-1].step==(n if k.startswith('states/') or k=='progress/optimizer_step' else steps)
        assert np.isfinite([q.value for q in v]).all() and np.all(np.diff([q.step for q in v])>0)
    values=lambda k:np.array([it.value for it in ev.Scalars(k)])
    if additional:
        assert np.allclose(values(keys[0]),values(keys[2])+values('states/loss_component/router_weighted'),atol=1e-6)
    else:assert np.array_equal(values(keys[0]),values(keys[1])) and np.array_equal(values(keys[0]),values(keys[2]))
    return dict(tags=keys,steps=steps,states=n)

def fit(x,d,seed,width,k,epochs,batch,lr,provenance,smoke=False,metric=None):
    from torch.utils.tensorboard import SummaryWriter
    assert x.ndim==2 and x.shape[0]%batch==0 and torch.isfinite(x).all()
    assert not x.requires_grad and x.dtype==torch.float32
    d.mkdir()
    dev=x.device
    torch.manual_seed(seed)
    center=x.mean(0)
    shape=dict(dim=x.shape[1],width=width,k=k)
    steps=6 if smoke else len(x)//batch*epochs
    cfg=dict(provenance=provenance,sha=fingerprint(x),batch=batch,epochs=epochs,lr=lr,shape=shape,
             seed=seed,steps=steps,smoke=smoke,items=len(x),device=str(dev),torch=str(torch.__version__),
             optimizer='Adam betas=(0.9,0.999), no weight decay, cosine final 10% after 5% warmup',
             objective='MSE per element',registry={'reconstruction':dict(coefficient=1.,reduction='mean over batch and dimensions')},
             lm_loss='NOT_APPLICABLE frozen network, only reconstructing hidden states',
             source={p.name:sha(p) for p in [HERE/'topk_sae.py',HERE/'sae_fit.py']})
    if metric is not None:
        cfg['registry']['reconstruction']['coefficient']=metric.recon_scale
        cfg['registry']['router']=dict(coefficient=metric.logit_scale,reduction='mean weighted squared errors over scores in batch')
        cfg.update(objective='normalized MSE plus weighted centered-score MSE',metric=metric.meta,
                   lm_loss='NOT_APPLICABLE frozen network, no next-token labels')
        cfg['source']['functional_sae.py']=sha(HERE/'functional_sae.py')
    save(d/'config.json',cfg)
    idx=torch.cat([torch.randperm(len(x),device=dev,generator=torch.Generator(device=dev).manual_seed(121600+e))
                   for e in range(1 if smoke else epochs)]).view(-1,batch)[:steps]
    assert len(idx)==steps
    def create():
        a=TopKSAE(**shape,center=center).to(dev)
        return a,torch.optim.Adam(a.parameters(),lr=lr,fused=(dev.type=='cuda'))
    net,opt=create()
    def update(a,o,i):
        z=(i+.5)/steps
        rate=lr*(z/.05 if z<.05 else .55+.45*math.cos((z-.05)/.95*math.pi))
        o.param_groups[0]['lr']=rate
        b=x[idx[i]]
        y,_,v=a(b)
        mse=(y-b).square().mean()
        loss=mse
        if metric is not None:
            recon=mse*metric.recon_scale
            penalty=metric(y-b,idx[i])
            extra=penalty*metric.logit_scale
            loss=recon+extra
        o.zero_grad(set_to_none=True)
        loss.backward()
        a.project_grad()
        torch.nn.utils.clip_grad_norm_(a.parameters(),1.)
        o.step()
        a.renorm()
        terms=[loss,(v>0).float().sum(-1).mean(),mse]
        if metric is not None:terms.extend([recon,penalty,extra])
        return torch.stack([t.detach()for t in terms]),rate
    ev=SummaryWriter(log_dir=str(d/'tensorboard'),flush_secs=12)
    start=time.monotonic()
    curve=[];chunk=[]
    marks={3 if smoke else steps//2,steps}
    for i in range(steps):
        terms,rate=update(net,opt,i)
        chunk.append(terms)
        s=i+1
        if s%50==0 or s in marks or s==1:
            val,active,raw,*extras=torch.stack(chunk).mean(0).tolist()
            assert math.isfinite(val) and math.isfinite(active)
            n=s*batch
            curve.append(dict(step=s,states=n,lr=rate,mse=raw,l0=active))
            if extras:curve[-1].update(total=val,recon=extras[0],router_raw=extras[1],router_weighted=extras[2])
            chunk=[]
            ev.add_scalar('states/train_total_loss',val,n)
            for axis,t in [('states',n),('updates',s)]:
                ev.add_scalar(axis+'/loss_component/reconstruction_raw',raw,t)
                ev.add_scalar(axis+'/loss_component/reconstruction_weighted',extras[0] if extras else raw,t)
                if extras:
                    ev.add_scalar(axis+'/loss_component/router_raw',extras[1],t)
                    ev.add_scalar(axis+'/loss_component/router_weighted',extras[2],t)
                    ev.add_scalar(axis+'/loss_component/router_coefficient',metric.logit_scale,t)
                    ev.add_scalar(axis+'/loss_component/reconstruction_coefficient',metric.recon_scale,t)
                    if axis=='updates':ev.add_scalar('updates/train_total_loss',val,t)
            for tag,v in [('updates/learning_rate',rate),('updates/mean_active',active),('progress/states_seen',n),
                          ('progress/effective_states_per_update',batch)]:ev.add_scalar(tag,v,s)
            ev.add_scalar('progress/optimizer_step',s,n)
        if s in marks:
            p=d/('final.pt' if s==steps else 'resume.pt')
            save_state(p,dict(model=net.state_dict(),optimizer=opt.state_dict(),config=cfg,step=s,states=s*batch,
                              generator='torch.randperm device cfg.device manual_seed(121600+epoch), one order per epoch'))
            ev.flush()
    ev.close()
    met=dict(config=cfg,wall_seconds=time.monotonic()-start,params=sum(p.numel() for p in net.parameters()),
             tb=verify_events(d,steps,steps*batch,metric is not None),checkpoint=sha(d/'final.pt'),last=curve[-1])
    def restore(p):
        obj=torch.load(p,map_location=dev,weights_only=False)
        assert obj['config']==cfg and obj['step']*batch==obj['states']
        a,o=create()
        a.load_state_dict(obj['model']);o.load_state_dict(obj['optimizer'])
        return a,o,obj['step']
    a,o,i=restore(d/'final.pt')
    assert i==steps and all(torch.equal(a.state_dict()[q],v) for q,v in net.state_dict().items())
    if smoke:
        r,op,s=restore(d/'resume.pt')
        for i in range(s,steps):update(r,op,i)
        delta=max(float((r.state_dict()[q]-v).abs().max()) for q,v in net.state_dict().items())
        assert s==3 and delta<1.e-5,delta
        met.update(max_restore_delta=delta)
    save(d/'curve.json',curve)
    save(d/'metrics.json',met)
    return a.eval().requires_grad_(False)

@torch.no_grad()
def check(a,x,batch=2048):
    from topk_sae import frequency
    denom=(x-x.mean(0)).square().sum().double()
    sse=0.;cos=0.;tot=0;counts=0;mass=0
    for bx in x.split(batch):
        y,i,v=a(bx)
        sse+=(bx-y).square().sum().double()
        cos+=torch.nn.functional.cosine_similarity(bx,y).sum().double()
        n,am=frequency(i,v,a.width)
        counts=counts+n;mass=mass+am;tot+=len(bx)
    stats=dict(fvu=float(sse/denom),cosine=float(cos/tot),mean_nonzero=float(counts.sum()/tot),
               dead=int((counts==0).sum()),positions=tot,width=a.width,dim=a.dim,k=a.k)
    return stats,counts,mass

def dense_codes(a,x):
    i,v=a.encode(x)
    return x.new_zeros(*x.shape[:-1],a.width).scatter_(-1,i,v)

