"""Shared model plus a zero-start conditional correction inside the U-Net decoder.

The caller restores the original network and optimizer first. No change to token
IDs, targets, routing labels or LM head. No retrieved examples at deployment.
"""
from universal import *
import torch
from fine_read import FineRead

def attach(m,c):
    cfg=c['refine']
    assert m.refine is None
    # Isolate this stream from resuming training, projection experiments and evaluation.
    device=m.tok_emb.weight.device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(c['seed']+177001)
        m.refine=FineRead(m.dim,**cfg['module'])
        if 'phrase' in cfg:m.refine.add_phrase(m.vocab,cfg['phrase'])
        if 'delivery' in cfg:
            from delivery import Delivery
            assert 'phrase' not in cfg and m.carrier=='lexical' and m.site=='after'
            m.refine.delivery_net=Delivery(m.dim,**cfg['delivery']['module'])
        m.refine=m.refine.to(device)
    m.destination=cfg['site']
    m.separate=cfg.get('separate',False)
    m.flow=cfg.get('flow','all')
    assert m.flow in {'all','replay','value','gate','write','parallel','relative','value_gate','value_write'}
    if m.flow not in ('all','replay'):
        assert m.separate and cfg['site']=='full'
        if m.flow not in ('parallel','relative'):
            assert m.use=='read' or getattr(m,'esrc',None)=='rr'
    if m.separate:
        assert m.refine.stop and m.destination=='full' and m.route in ('flat','nested','product') and all(v==0 or k=='token' for k,v in c['fork']['scales'].items())
    if 'latent' in cfg:
        from contexts import ContextChoice
        l=cfg['latent']
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(c['seed']+177002)
            m.choice=ContextChoice(m.dim,**l['module']).to(device)
        m.selector_stop=l['only']

class Continual:
    @torch.no_grad()
    def __init__(self,m,opt,c,d,dst):
        t0=time.monotonic()
        g=c['refine']
        self.token_policy=g['tokens']
        assert self.token_policy in ('all','prior')
        self.word=m.tok_emb.weight.detach().clone()
        seq=d['x'][:d['warm']].flatten(0,1)
        self.used=torch.zeros(len(self.word),device=seq.device,dtype=torch.bool)
        self.used[torch.unique(seq)] = True
        attach(m,c)
        self.combination=m.refine.combination
        params=[p for name,p in m.refine.named_parameters() if p.requires_grad and not name.startswith(('shift.','remap.','remap_late.','delivery_net.'))]
        if 'delivery' in g:
            assert all(v==0 for v in c['fork']['scales'].values()) and g['tokens']=='all' and m.separate
            spec=g['delivery']
            size=int(spec.get('samples',4096))
            rng=np.random.default_rng([c['world'],171218])
            ix=rng.choice(len(seq),size,replace=False)
            ids=seq.index_select(0,torch.as_tensor(ix,device=seq.device))
            net=m.refine.delivery_net
            net.feature.fit(m.tok_emb(ids))
            factor=float(spec['scale'])
            params_edit=list(net.parameters())
            assert {id(x) for x in params}.isdisjoint({id(x) for x in params_edit})
            opt.add_param_group(dict(params=params_edit,scale=factor,lr=torch.tensor(c['lr']*factor,device=seq.device),weight_decay=c['decay']))
            st=net.feature.state_dict()
            save(dst/'delivery.json',dict(rows=digest(ix),samples=size,start=d['warm'],
                 shape=list(ids.shape),weights={k:digest(v.detach().cpu().numpy()) for k,v in st.items()}))
        if 'phrase' in g:
            assert all(v==0 for v in c['fork']['scales'].values()) and g['tokens']=='all' and m.separate
            for batch in seq.split(4096):
                m.refine.phrase.calibrate(batch)
            factor=float(g['phrase']['scale'])
            phrase_params=[m.refine.remap.weight]
            if hasattr(m.refine,"remap_late"):
                phrase_params.append(m.refine.remap_late.weight)
            opt.add_param_group(dict(params=phrase_params,scale=factor,lr=torch.tensor(c['lr']*factor,device=seq.device),weight_decay=c['decay']))
            st=m.refine.phrase.state_dict()
            save(dst/'phrase.json',dict(num_examples=len(seq),start=d['warm'],keys={key:dict(n=v.numel(),sha=digest(v.cpu().numpy()),seen=int(v.sum()) if v.dtype==torch.bool else None) for key,v in st.items()}))
        if self.combination:
            assert all(v==0 for v in c['fork']['scales'].values()) and g['tokens']=='all'
            factor=self.combination['scale']
            opt.add_param_group(dict(params=[m.refine.shift.weight],scale=float(factor),
                                      lr=torch.tensor(c['lr']*factor,device=seq.device),weight_decay=c['decay']))
        opt.add_param_group(dict(params=params,scale=float(g['scale']),
                                 lr=torch.tensor(c['lr']*g['scale'],device=seq.device),weight_decay=c['decay']))
        # At this point the correction is exactly zero, so the shared network
        # predicts as before. Prepare old context directions without targets.
        k=g['rank']
        assert 0<=k<=m.dim and g['protect'] in ('energy','random','off')
        assert (g['protect']=='off')==(k==0)
        self.U=self.word.new_empty((m.dim,0))
        audit=dict(k=k,method=g['protect'],old_tokens=int(self.used.sum()),stage=d['warm'],
                   site=g['site'],scales=[p['scale'] for p in opt.param_groups])
        if k:
            rng=np.random.default_rng([c['world'],171216])
            start=d['base']*c['batch']
            ids=start+rng.choice(len(seq)-start,4096,replace=False)
            assert ids.min()>=start and ids.max()<len(seq)
            ctx=[]
            contexts=[]
            contents=[]
            for sub in torch.as_tensor(ids,device=seq.device).split(256):
                x=seq.index_select(0,sub)
                with torch.autocast('cuda',torch.bfloat16,enabled=c['bf16']):
                    z=m(x,last=True,trace=True)
                    assert not z['refinement'].any()
                    h=z['attention']-z['merged']
                    a=m.refine.gate_input(z['fine'],z['coarse'],m.dec_moe_norm(z['attention']),h,m.tok_emb(x))
                    ctx.append(a[:,-1].float())
                    if m.refine.coding is not None:
                        from fine_read import _rms_norm
                        contents.append(_rms_norm(z['original_read'][:,-1]).float())
                    if m.choice is not None:
                        assert not z['strength'].any()
                        contexts.append(z['merged'][:,-1].float())
            u=torch.cat(ctx).cpu().double()
            assert u.isfinite().all() and u.norm()>0
            if g['protect']=='energy':
                _,_,vh=torch.linalg.svd(u,full_matrices=False)
                base=vh[:k].T.contiguous()
            else:
                a=torch.tensor(rng.standard_normal((m.dim,k)))
                base=torch.linalg.qr(a,mode='reduced').Q
            torch.testing.assert_close(base.T@base,torch.eye(k,dtype=base.dtype))
            self.U=base.to(self.word).contiguous()
            audit.update(rows=digest(ids),gate_signal=digest(u.numpy()),basis=digest(self.U.cpu().numpy()),
                         fraction=float((u@base).square().sum()/u.square().sum()),samples=len(u),
                         projection_macs=2*k*m.dim*g['module']['width'])
            m.refine.project_gate_(self.U)
            if self.combination:
                m.refine.retained.sub_(self.U@self.U.T)
                audit['context_projection_macs']=2*k*m.dim*m.dim
            if m.refine.coding is not None:
                from content_setup import initialize
                audit['coding']=initialize(m.refine,torch.cat(contents),c,dst)
            if m.choice is not None:
                l=g['latent']
                n=m.choice.count
                assert 1<n<=len(u)
                stock=torch.cat(contexts,0).cpu()
                states=stock[:n].clone()
                if l['origin']=='random':
                    # Preserve the length distribution and destroy the coupling to the decoder.
                    states=states[:,rng.permutation(m.dim)].clone()
                elif l['origin']=='mean':
                    states[:]=states.mean(0)
                else:
                    assert l['origin']=='sample'
                assert states.isfinite().all()
                m.choice.states.copy_(states)
                opt.add_param_group(dict(params=list(m.choice.parameters()),scale=float(l['scale']),
                                    lr=torch.tensor(c['lr']*l['scale'],device=seq.device),weight_decay=c['decay']))
                audit.update(choice=dict(source=l['origin'],states=digest(states.numpy()),
                        count=n,scale=l['scale'],context_macs=2*k*m.dim*n))
        else:assert m.choice is None
        self.initial=m.refine.gate.weight.detach().clone()
        torch.cuda.synchronize()
        audit['calibration_sec']=time.monotonic()-t0
        save(dst/'refine.json',audit)

    @torch.no_grad()
    def apply(self,m):
        if self.token_policy=='prior':
            w=m.tok_emb.weight
            w.copy_(torch.where(self.used[:,None],self.word,w))
        m.refine.project_gate_(self.U)
        if m.choice is not None:m.choice.project_(self.U)

    @torch.no_grad()
    def verify(self,m,dst):
        shift=(m.tok_emb.weight-self.word).norm(dim=-1)
        if self.token_policy=='prior':assert not shift[self.used].any()
        if hasattr(m.refine,'delivery_net'):
            assert not shift.any()
            save(dst/'delivery_end.json',dict(norm=m.refine.delivery_net.up.weight.norm().item(),token_moved=0))
        if hasattr(m.refine,'phrase'):
            assert not shift.any()
            save(dst/'phrase_end.json',dict(norm=m.refine.remap.weight.norm().item(),token_moved=0))
        if self.combination:
            assert not shift.any()
            old=(m.refine.shift.weight@self.U).norm().item()
            mag=m.refine.shift.weight.norm().item()
            assert old<1.e-5*(1+mag)
            save(dst/'shift_end.json',dict(norm=mag,overlap=old,token_moved=0))
        a=m.refine.gate.weight
        leaked=(a@self.U).norm().item()
        assert leaked<1e-5*(1+a.norm().item())
        if m.choice is not None:
            w=m.choice.score.weight
            overlap=(w@self.U).norm().item()
            assert overlap<1e-5*(1+w.norm().item())
            save(dst/'choice_end.json',dict(norm=w.norm().item(),overlap=overlap,
                 source=digest(m.choice.states.cpu().numpy())))
        save(dst/'refine_end.json',dict(forbidden=leaked,change=(a-self.initial).norm().item(),
             residual=m.refine.back.weight.norm().item(),old=shift[self.used].norm().item(),
             new=shift[~self.used].norm().item()))

