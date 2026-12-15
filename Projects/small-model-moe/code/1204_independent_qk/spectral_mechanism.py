"""Single-event low-rank decomposition with matched spectrum projections."""
import hashlib
import json
import math
import time
from pathlib import Path
import torch
import torch.distributed as dist
from torch import nn
from rankone import ExtractionResult, TARGET_SUFFIXES, rankone_modules
from subspace_extraction import CoreLinear, CoreAdamW, angle_summary


def project_spectrum(matrix,fixed,policy):
    if matrix.is_cuda:
        result,s=project_spectrum(matrix.cpu(),fixed.cpu(),policy)
        return result.to(matrix.device),s.to(matrix.device)
    left,s,right=torch.linalg.svd(matrix.float(),full_matrices=False)
    if policy=='fixed':result=(left*fixed)@right
    elif policy=='capped':result=matrix if s[0]<=fixed[0] else (left*s.clamp_max(fixed[0]))@right
    elif policy=='free':result=matrix
    else:raise ValueError(policy)
    return result,s


class SpectrumLinear(CoreLinear):
    def __init__(self,weight,bias=None):
        super().__init__(weight,bias)
        self.register_buffer('fixed_spectrum',torch.empty(0,device=weight.device))
        self.register_buffer('spectral_cap',torch.tensor(float('nan'),device=weight.device))
        self.register_buffer('projection_steps',torch.zeros((),device=weight.device,dtype=torch.int64))
        self.register_buffer('projection_hits',torch.zeros((),device=weight.device,dtype=torch.int64))
        self.register_buffer('projection_correction_sum',torch.zeros((),device=weight.device))

    def forward(self,x):
        with torch.autocast(device_type=self.residual.device.type,enabled=False):
            weight=self.effective_weight()
        return torch.nn.functional.linear(x,weight,self.bias)

    @torch.no_grad()
    def append_block(self,left,right):
        if self.rank:raise RuntimeError('single-event experiment cannot expand twice')
        changes,error=super().append_block(left,right)
        if error>1e-5:raise RuntimeError(f'extraction continuity exceeds protocol: {error}')
        self.fixed_spectrum=torch.linalg.svdvals(self.core.float().cpu()).to(self.core.device)
        self.spectral_cap.copy_(self.fixed_spectrum[0])
        return changes,error


def convert_spectrum(model):
    selected=[]
    for name,module in list(model.named_modules()):
        if isinstance(module,nn.Linear) and name.endswith(TARGET_SUFFIXES):
            parent,leaf=name.rsplit('.',1)
            setattr(model.get_submodule(parent),leaf,SpectrumLinear(module.weight,module.bias));selected.append(name)
    assert len(selected)==7*len(model.layers)
    return selected


class SpectrumAdamW(CoreAdamW):
    """Exact ordinary AdamW until each matrix's event; zero new geometric states."""
    def __init__(self,model,lr,betas=(.9,.95),eps=1e-8,weight_decay=.1,step_mode='grouped'):
        super().__init__(model,lr,betas,eps,weight_decay,step_mode)
        self.policy='free';decay=[];no_decay=[]
        for name,p in model.named_parameters():
            owner=self._module(name)
            if name.endswith(('.u','.v','.core')):continue
            if name.endswith('.residual') and owner.rank:continue
            (decay if p.ndim>=2 and name!='log_alpha' else no_decay).append(p)
        self.ordinary=torch.optim.AdamW([{'params':decay,'weight_decay':weight_decay},
            {'params':no_decay,'weight_decay':0.}],lr=lr,betas=betas,eps=eps)

    @torch.no_grad()
    def step(self):
        hidden=[]
        for name,p in self.model.named_parameters():
            module=self._module(name)
            geometric=module is not None and module.rank>0 and name.endswith(('.residual','.u','.v','.core'))
            if not geometric:hidden.append((p,p.grad));p.grad=None
        super().step()
        for p,grad in hidden:p.grad=grad
        for group in self.ordinary.param_groups:group['lr']=self.defaults['lr']
        self.ordinary.step()
        distributed=dist.is_available() and dist.is_initialized();rank=dist.get_rank() if distributed else 0
        modules=[m for _,m in rankone_modules(self.model) if m.rank]
        if rank==0:
            for m in modules:
                before=m.core.detach().clone();projected,s=project_spectrum(before,m.fixed_spectrum,self.policy)
                correction=float((projected-before).norm()/before.norm().clamp_min(1e-12))
                m.core.copy_(projected);m.projection_steps.add_(1)
                m.projection_hits.add_(int(s[0]>m.spectral_cap*(1+1e-6)))
                m.projection_correction_sum.add_(correction)
                actual=torch.linalg.svdvals(m.core.float().cpu());fixed=m.fixed_spectrum.cpu();cap=float(m.spectral_cap)
                violation=(float((actual-fixed).abs().max()/cap) if self.policy=='fixed'
                    else max(0.,float(actual[0]/cap-1)) if self.policy=='capped' else 0.)
                if violation>1e-5 or not math.isfinite(violation):raise RuntimeError(f'spectrum projection violation: {violation}')
        if distributed and modules:
            flat=torch.cat([torch.cat([m.core.flatten(),torch.stack([m.projection_steps.float(),m.projection_hits.float(),m.projection_correction_sum])]) for m in modules])
            dist.broadcast(flat,0);offset=0
            for m in modules:
                m.core.copy_(flat[offset:offset+m.core.numel()].reshape_as(m.core));offset+=m.core.numel()
                m.projection_steps.copy_(flat[offset].long());m.projection_hits.copy_(flat[offset+1].long())
                m.projection_correction_sum.copy_(flat[offset+2]);offset+=3

    def on_extraction(self,replacements):
        super().on_extraction(replacements)
        removed={id(self.model.get_submodule(name.rsplit('.',1)[0]).residual)
                 for name in replacements if name.endswith('.core')}
        for group in self.ordinary.param_groups:
            for p in group['params']:
                if id(p) in removed:self.ordinary.state.pop(p,None)
            group['params']=[p for p in group['params'] if id(p) not in removed]

    def state_dict(self):
        state=super().state_dict();state.update(ordinary=self.ordinary.state_dict(),spectrum_policy=self.policy);return state

    def load_state_dict(self,state):
        super().load_state_dict(state)
        if state['spectrum_policy']!=self.policy:raise ValueError('spectrum policy changed on resume')
        self.ordinary.load_state_dict(state['ordinary'])


class EventScheduler:
    def __init__(self,cfg,model):
        self.settings=cfg['spectral_mechanism'];raw=Path(self.settings['event_plan']).read_bytes()
        plan=json.loads(raw);assert plan['locked'] and plan['events']
        self.digest=hashlib.sha256(raw).hexdigest();self.events=sorted(plan['events'],key=lambda x:(x['step'],x['module']))
        self.cursor=0;self.anchors={};self.last=-1

    def state_dict(self):return dict(digest=self.digest,cursor=self.cursor,anchors=self.anchors,last=self.last)

    def load_state_dict(self,state):
        assert state['digest']==self.digest,'event plan changed on resume'
        self.cursor=state['cursor'];self.anchors=state['anchors'];self.last=state['last']

    @torch.no_grad()
    def run(self,model,step,tolerance):
        if step<=self.last:raise RuntimeError('event replay step repeated')
        self.last=step;distributed=dist.is_available() and dist.is_initialized();rank=dist.get_rank() if distributed else 0
        events=[];checks=[];replacements={};modules=dict(rankone_modules(model))
        while self.cursor<len(self.events) and self.events[self.cursor]['step']<=step:
            event=self.events[self.cursor];assert event['step']==step,'missed locked extraction event'
            name=event['module'];m=modules[name];b=event['b'];assert m.rank==0
            if rank==0:
                u,s,vh=torch.linalg.svd(m.effective_weight().float().cpu(),full_matrices=False)
                left=u[:,:b].contiguous().to(m.residual.device);right=vh[:b].T.contiguous().to(m.residual.device)
            else:left=torch.empty(m.out_features,b,device=m.residual.device);right=torch.empty(m.in_features,b,device=m.residual.device)
            if distributed:dist.broadcast(left,0);dist.broadcast(right,0)
            changes,error=m.append_block(left,right);replacements.update({name+'.'+k:v for k,v in changes.items()})
            self.anchors[name]=dict(u=m.u.detach().cpu().clone(),v=m.v.detach().cpu().clone())
            events.append(dict(event='rankone_extraction',step=step,module=name,expert_index=0,block_size=b,
                reason='locked_single_event',effective_weight_relative_fro_change=error,
                fixed_spectrum=m.fixed_spectrum.tolist(),spectral_cap=float(m.spectral_cap),**m.diagnostics()))
            self.cursor+=1
        if step%32==0 or step==3576:
            if rank==0:
                for name,m in modules.items():
                    if not m.rank:continue
                    s=torch.linalg.svdvals(m.core.float().cpu())
                    uc=m.u.cpu().double();vc=m.v.cpu().double();bc=m.core.cpu().double()
                    ru=torch.linalg.qr(uc,mode='reduced').R;rv=torch.linalg.qr(vc,mode='reduced').R
                    es=torch.linalg.svdvals(ru@bc@rv.T)
                    cap=float(m.spectral_cap);policy=self.settings['policy']
                    error=float((es-m.fixed_spectrum.cpu()).abs().max()/cap) if policy=='fixed' else max(0.,float(es[0]/cap-1)) if policy=='capped' else 0.
                    if error>1e-5:raise RuntimeError(f'effective extracted spectrum audit failed: {error}')
                    a=self.anchors[name]
                    checks.append(dict(event='spectrum_audit',step=step,module=name,policy=policy,
                        core_spectrum=s.tolist(),extracted_spectrum=es.tolist(),fixed_spectrum=m.fixed_spectrum.tolist(),
                        spectral_cap=cap,relative_spectrum_violation=error,residual_norm=float(torch.linalg.svdvals(m.projected_residual().cpu())[0]),
                        effective_weight_norm=float(torch.linalg.svdvals(m.effective_weight().cpu())[0]),
                        left_angles=angle_summary(a['u'].double(),uc),right_angles=angle_summary(a['v'].double(),vc),
                        projection_steps=int(m.projection_steps),projection_hits=int(m.projection_hits),
                        correction_sum=float(m.projection_correction_sum),**m.diagnostics()))
        return ExtractionResult(bool(replacements),events,replacements,checks)
