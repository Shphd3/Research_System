"""Section13: independent cores, block-preserving tangent updates, causal extraction."""
import hashlib
import json
import math
import time
from pathlib import Path
import torch
import torch.distributed as dist
from torch import nn
from rankone import RankOneLinear, GeometryAdamW, TARGET_SUFFIXES, complement, rankone_modules, ExtractionResult
from subspace_extraction import choose_block, angle_summary
from spectral_mechanism import project_spectrum


def root_rank():
    return not dist.is_initialized() or dist.get_rank()==0


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def block_tangent(u,d,sizes):
    """Project the Adam-preconditioned direction, not its input gradient."""
    projected=d-u@(u.T@d);offset=0
    for b in sizes:
        q=u[:,offset:offset+b];a=q.T@d[:,offset:offset+b]
        projected[:,offset:offset+b]+=q@((a-a.T)*.5);offset+=b
    return projected


def polar_cpu(candidate):
    # FP64 avoids the device FP32 orthogonality floor measured in section12.
    gram=candidate.T@candidate;e,v=torch.linalg.eigh(gram)
    if not torch.isfinite(e).all() or float(e.min())<=0:raise RuntimeError('singular polar retraction')
    return candidate@((v*e.rsqrt())@v.T)


def retract_blocks(u,d,sizes,lr):
    u=u.detach().cpu().double();d=d.detach().cpu().double()
    tangent=block_tangent(u,d,sizes);candidate=u-lr*tangent;result=polar_cpu(candidate)
    cross=u.T@tangent;offset=0
    for b in sizes:cross[offset:offset+b,offset:offset+b]=0;offset+=b
    return result,dict(active_cross_block_max=float(cross.abs().max()),
        active_step_norm=float((lr*tangent).norm()),
        retraction_correction=float((result-candidate).norm()),
        actual_cross_block_change=float((u.T@(result-candidate)).abs().max()))


class BlockLinear(RankOneLinear):
    def __init__(self,weight,bias=None):
        super().__init__(weight,bias);self.blocks=nn.ParameterList()
        self.register_buffer('block_sizes',torch.empty(0,dtype=torch.int64,device=weight.device))
        self.register_buffer('fixed_spectrum',torch.empty(0,device=weight.device))
        self.register_buffer('caps',torch.empty(0,device=weight.device))
        self.register_buffer('birth_steps',torch.empty(0,dtype=torch.int64,device=weight.device))
        self.register_buffer('projection_counts',torch.empty(0,dtype=torch.int64,device=weight.device))
        self.register_buffer('correction_sums',torch.empty(0,device=weight.device))

    def effective_weight(self):
        r=self.projected_residual();offset=0
        for core,b in zip(self.blocks,self.sizes):
            r=r+self.u[:,offset:offset+b]@core@self.v[:,offset:offset+b].T;offset+=b
        return r

    @property
    def sizes(self):return self.block_sizes.tolist()

    def forward(self,x):
        with torch.autocast(device_type=self.residual.device.type,enabled=False):w=self.effective_weight()
        return torch.nn.functional.linear(x,w,self.bias)

    def allocate(self,sizes):
        device=self.residual.device;q=sum(sizes)
        self.u=nn.Parameter(torch.empty(self.out_features,q,device=device));self.v=nn.Parameter(torch.empty(self.in_features,q,device=device))
        self.blocks=nn.ParameterList([nn.Parameter(torch.empty(b,b,device=device)) for b in sizes])
        self.block_sizes=torch.tensor(sizes,dtype=torch.int64,device=device)
        self.fixed_spectrum=torch.empty(q,device=device);self.caps=torch.empty(len(sizes),device=device)
        self.birth_steps=torch.empty(len(sizes),dtype=torch.int64,device=device)
        self.projection_counts=torch.empty(len(sizes),dtype=torch.int64,device=device)
        self.correction_sums=torch.empty(len(sizes),device=device)

    @torch.no_grad()
    def append_block(self,left,right,step):
        before=self.effective_weight().detach().cpu().double()
        residual=self.projected_residual().detach().cpu().double()
        old_u=self.u.detach().cpu().double();old_v=self.v.detach().cpu().double()
        left=left.cpu().double();right=right.cpu().double()
        for _ in range(2):
            left-=old_u@(old_u.T@left);right-=old_v@(old_v.T@right)
        left=torch.linalg.qr(left,mode='reduced').Q;right=torch.linalg.qr(right,mode='reduced').Q
        core=left.T@residual@right;u=torch.cat([old_u,left],1);v=torch.cat([old_v,right],1)
        if u.shape[1]>=self.max_rank:raise RuntimeError('nontrivial residual space required')
        changes={};device=self.residual.device
        for key,value in [('u',u),('v',v)]:
            old=getattr(self,key);new=nn.Parameter(value.float().to(device));setattr(self,key,new);changes[key]=(old,new)
        index=len(self.blocks);self.blocks.append(nn.Parameter(core.float().to(device)))
        changes[f'blocks.{index}']=(None,self.blocks[-1])
        # Projection, rather than rebuilding old cores, preserves every old block.
        self.residual.copy_(complement(residual,u,v).float().to(device))
        spectrum=torch.linalg.svdvals(core).float().to(device);b=left.shape[1]
        self.block_sizes=torch.cat([self.block_sizes,torch.tensor([b],device=device)])
        self.fixed_spectrum=torch.cat([self.fixed_spectrum,spectrum]);self.caps=torch.cat([self.caps,spectrum[:1]])
        self.birth_steps=torch.cat([self.birth_steps,torch.tensor([step],device=device)])
        self.projection_counts=torch.cat([self.projection_counts,torch.zeros(1,dtype=torch.int64,device=device)])
        self.correction_sums=torch.cat([self.correction_sums,torch.zeros(1,device=device)])
        after=self.effective_weight().detach().cpu().double()
        error=float((after-before).norm()/before.norm().clamp_min(1e-30))
        if not math.isfinite(error) or error>1e-5:raise RuntimeError(f'block extraction continuity failed: {error}')
        return changes,error


def convert_blocks(model):
    names=[]
    for name,m in list(model.named_modules()):
        if isinstance(m,nn.Linear) and name.endswith(TARGET_SUFFIXES):
            parent,leaf=name.rsplit('.',1);setattr(model.get_submodule(parent),leaf,BlockLinear(m.weight,m.bias));names.append(name)
    assert len(names)==len(model.layers)*len(TARGET_SUFFIXES)
    return names


class BlockAdamW(GeometryAdamW):
    def __init__(self,model,lr,betas=(.9,.95),eps=1e-8,weight_decay=.1,step_mode='grouped'):
        super().__init__(model,lr,betas,eps,weight_decay,step_mode);self.policy='free'
        decay=[];nodecay=[]
        for name,p in model.named_parameters():
            owner=self.owner(name)
            if owner is not None and (not name.endswith('.residual') or owner.rank):continue
            (decay if p.ndim>=2 and name!='log_alpha' else nodecay).append(p)
        self.ordinary=torch.optim.AdamW([dict(params=decay,weight_decay=weight_decay),dict(params=nodecay,weight_decay=0.)],lr=lr,betas=betas,eps=eps)
        self.last_profile={};self.last_retraction={};self.scale_unextracted=False;self.record_updates=False;self.last_updates={}
        self.record_effective_updates=False;self.last_effective_updates={};self.last_update_diagnostics_seconds=0.;self.lr_contract=None

    def owner(self,name):
        parent=name.split('.blocks.')[0] if '.blocks.' in name else name.rsplit('.',1)[0]
        try:m=self.model.get_submodule(parent)
        except AttributeError:return None
        return m if isinstance(m,BlockLinear) else None

    @torch.no_grad()
    def step(self):
        start=time.perf_counter();directions={};b1,b2=self.defaults['betas'];lr=self.defaults['lr'];eps=self.defaults['eps']
        update_snapshots={n:p.detach().clone() for n,p in self.model.named_parameters() if self.owner(n) is not None} if self.record_updates and root_rank() else {}
        effective_before={name:self._components(m) for name,m in rankone_modules(self.model)} if self.record_updates and self.record_effective_updates and root_rank() else {}
        for name,p in self.model.named_parameters():
            m=self.owner(name)
            if m is None or not m.rank or p.grad is None:continue
            if name not in self.state:self.state[name]=self._new_state(name,p)
            state=self.state[name];g=p.grad.float()
            state['exp_avg'].mul_(b1).add_(g,alpha=1-b1);state['exp_avg_sq'].mul_(b2).addcmul_(g,g,value=1-b2);state['age'].add_(1)
            age=state['age'].float()[None,:] if name.endswith(('.u','.v')) else state['age'].float()
            directions[name]=(state['exp_avg']/(1-b1**age))/((state['exp_avg_sq']/(1-b2**age)).sqrt()+eps)
        moments_done=time.perf_counter();retractions={}
        modules=[(n,m) for n,m in rankone_modules(self.model) if m.rank]
        residual_proposals={name:m.residual*(1-lr*self.defaults['weight_decay'])-lr*float(self.defaults.get('residual_lr_multiplier',1.))*complement(directions[name+'.residual'],m.u,m.v)
            for name,m in modules if name+'.residual' in directions}
        if root_rank():
            for name,m in modules:
                retractions[name]={}
                for side in ['u','v']:
                    p=getattr(m,side);d=directions.get(name+'.'+side,torch.zeros_like(p))
                    direction_multiplier=float(self.defaults.get('direction_lr_multiplier',1.))
                    if direction_multiplier==0:d=torch.zeros_like(p)
                    value,stats=retract_blocks(p,d,m.sizes,lr*direction_multiplier)
                    stats['frozen']=direction_multiplier==0
                    p.copy_(value.float().to(p.device));retractions[name][side]=stats
                offset=0
                for j,(core,b) in enumerate(zip(m.blocks,m.sizes)):
                    d=directions.get(f'{name}.blocks.{j}')
                    if d is not None:core.add_(d,alpha=-lr*float(self.defaults.get('core_lr_multiplier',1.)))
                    before=core.detach().cpu();fixed=m.fixed_spectrum[offset:offset+b].cpu()
                    # Free really skips spectral SVD/projection; audit remains every32 steps.
                    projected=before if self.policy=='free' else project_spectrum(before,fixed,self.policy)[0]
                    correction=float((projected-before).norm()/before.norm().clamp_min(1e-30))
                    m.projection_counts[j]+=int(correction>0);m.correction_sums[j]+=correction
                    core.copy_(projected.to(core.device));offset+=b
        if dist.is_initialized() and modules:
            # One collective for all bases, independent cores and counter buffers.
            tensors=[t for _,m in modules for t in [m.u,m.v,*m.blocks,m.projection_counts,m.correction_sums]]
            flat=torch.cat([t.detach().flatten().float() for t in tensors]);dist.broadcast(flat,0);offset=0
            for t in tensors:t.copy_(flat[offset:offset+t.numel()].reshape_as(t));offset+=t.numel()
        polar_done=time.perf_counter()
        for name,m in modules:
            if name in residual_proposals:m.residual.copy_(complement(residual_proposals[name],m.u,m.v))
        for group in self.ordinary.param_groups:group['lr']=lr
        c=float(self.defaults.get('residual_lr_multiplier',1.))
        if self.scale_unextracted and c!=1:
            target={id(m.residual) for _,m in rankone_modules(self.model) if not m.rank}
            original=self.ordinary.param_groups;temporary=[]
            for group in original:
                for selected in [True,False]:
                    parameters=[p for p in group['params'] if (id(p) in target)==selected]
                    if parameters:
                        g={**group,'params':parameters}
                        if selected:g.update(lr=lr*c,weight_decay=group['weight_decay']/c)
                        temporary.append(g)
            self.ordinary.param_groups=temporary
            try:self.ordinary.step()
            finally:self.ordinary.param_groups=original
        else:self.ordinary.step()
        self.last_updates={n:dict(relative=float((p-update_snapshots[n]).norm()/update_snapshots[n].norm().clamp_min(1e-30)),
            absolute=float((p-update_snapshots[n]).norm())) for n,p in self.model.named_parameters() if n in update_snapshots}
        self.last_profile=dict(moments_seconds=moments_done-start,basis_core_seconds=polar_done-moments_done,residual_ordinary_seconds=time.perf_counter()-polar_done)
        self.last_retraction=retractions
        diagnostics_started=time.perf_counter();self.last_effective_updates={}
        for name,m in rankone_modules(self.model):
            if name not in effective_before:continue
            old=effective_before[name];new=self._components(m);w=self._compose(old);scale=w.norm().clamp_min(1e-30)
            deltas={}
            for group,fields in [('R',['r']),('UV',['u','v']),('B',['b'])]:
                mixed={**old,**{key:new[key] for key in fields}};deltas[group]=self._compose(mixed)-w
            total=self._compose(new)-w
            self.last_effective_updates[name]={**{key:float(value.norm()/scale) for key,value in deltas.items()},
                'total':float(total.norm()/scale),'interaction':float((total-sum(deltas.values())).norm()/scale)}
        self.last_update_diagnostics_seconds=time.perf_counter()-diagnostics_started

    @staticmethod
    def _components(m):
        return dict(r=m.residual.detach().cpu().double(),u=m.u.detach().cpu().double(),v=m.v.detach().cpu().double(),
            b=[p.detach().cpu().double() for p in m.blocks],sizes=m.sizes)

    @staticmethod
    def _compose(c):
        value=complement(c['r'],c['u'],c['v']);offset=0
        for b,size in zip(c['b'],c['sizes']):value=value+c['u'][:,offset:offset+size]@b@c['v'][:,offset:offset+size].T;offset+=size
        return value

    def on_extraction(self,replacements):
        reports={};affected={name.split('.blocks.')[0] if '.blocks.' in name else name.rsplit('.',1)[0] for name in replacements}
        for name,(old,new) in replacements.items():
            if name.endswith(('.u','.v')):
                state=self.state.get(name)
                if state:
                    extra=new.shape[1]-old.shape[1]
                    for field in ['exp_avg','exp_avg_sq']:state[field]=torch.cat([state[field],torch.zeros(new.shape[0],extra,device=new.device)],1)
                    state['age']=torch.cat([state['age'],torch.zeros(extra,dtype=torch.int64,device=new.device)])
            elif '.blocks.' in name:self.state[name]=self._new_state(name,new)
        for prefix in affected:
            m=self.model.get_submodule(prefix);p=m.residual;old=self.state.pop(prefix+'.residual',None)
            ordinary=self.ordinary.state.pop(p,None)
            for group in self.ordinary.param_groups:group['params']=[x for x in group['params'] if x is not p]
            self.state[prefix+'.residual']=self._new_state(prefix+'.residual',p)
            reports[prefix]=dict(residual_reset=True,residual_age_before=int(old['age']) if old else float(ordinary['step']) if ordinary else 0,
                residual_age_after=0,new_block_age=0,old_blocks_preserved=True,
                block_ages=[int(self.state.get(f'{prefix}.blocks.{i}',{}).get('age',0)) for i in range(len(m.blocks))])
        return reports

    def state_dict(self):
        p=super().state_dict();p.update(ordinary=self.ordinary.state_dict(),policy=self.policy,contract='independent_blocks_cpu_fp64_polar_v1',scale_unextracted=self.scale_unextracted,group_lr_contract=self.lr_contract);return p

    def load_state_dict(self,p):
        assert p['contract']=='independent_blocks_cpu_fp64_polar_v1' and p['policy']==self.policy
        assert p.get('scale_unextracted',False)==self.scale_unextracted,'pre-extraction LR protocol changed on resume'
        assert p.get('group_lr_contract')==self.lr_contract,'group LR contract changed on resume'
        super().load_state_dict(p);self.ordinary.load_state_dict(p['ordinary'])


def observe(weight,step):
    w=weight.detach().cpu().double();u,s,vh=torch.linalg.svd(w,full_matrices=False)
    error=float(((u*s)@vh-w).norm()/w.norm().clamp_min(1e-30))
    if error>1e-5:raise RuntimeError('observation SVD reconstruction failed')
    keep=min(len(s),65)
    return dict(step=step,u=u[:,:keep],v=vh[:keep].T.contiguous(),s=s[:keep],energy=s.square().sum()),u,s,vh


class MultiScheduler:
    def __init__(self,cfg,model):
        self.cfg=dict(cfg);self.history={};self.events=[];self.anchors={};self.last=-1;self.cursor=0;self.optimizer=None;self.spectral_history={}
        self.mode=cfg['mode'];self.digest=None;self.plan=[]
        if self.mode!='online':
            raw=Path(cfg['event_plan']).read_bytes();plan=json.loads(raw);assert plan['locked']
            self.digest=hashlib.sha256(raw).hexdigest();self.plan=sorted(plan['events'],key=lambda e:(e['step'],e['module']))
            if self.mode=='single':self.plan=[e for e in self.plan if e['block_index']==0]
            if self.mode=='rank_matched':
                by={}
                for e in self.plan:by.setdefault(e['module'],[]).append(e)
                self.plan=sorted([dict(module=n,step=es[-1]['step'],b=sum(e['b'] for e in es),block_index=0) for n,es in by.items()],key=lambda e:(e['step'],e['module']))

    def state_dict(self):return dict(cfg=self.cfg,history=self.history,events=self.events,anchors=self.anchors,last=self.last,cursor=self.cursor,digest=self.digest,spectral_history=self.spectral_history)

    def load_state_dict(self,s):
        assert s['cfg']==self.cfg and s['digest']==self.digest,'scheduler contract or plan changed'
        for k in ['history','events','anchors','last','cursor']:setattr(self,k,s[k])
        self.spectral_history=s.get('spectral_history',{})

    def bootstrap_fork(self,state,model):
        # Common mature blocks retain their original extraction anchors; only
        # the new experiment's observation/event history starts afresh.
        self.anchors={k:dict(u=v['u'].clone(),v=v['v'].clone()) for k,v in state['anchors'].items()}
        for name,m in rankone_modules(model):
            offset=0
            for j,size in enumerate(m.sizes):
                self.anchors.setdefault(f'{name}:{j}',dict(u=m.u[:,offset:offset+size].detach().cpu().clone(),v=m.v[:,offset:offset+size].detach().cpu().clone()));offset+=size

    def save_plan(self,step):
        if self.mode=='online' and root_rank():atomic_json(self.cfg['output_plan'],dict(locked=step==self.cfg['end_step'],events=self.events,
            complete_through_step=step,contract=self.cfg,source_sha256=self.cfg.get('source_sha256')))

    @torch.no_grad()
    def audit(self,model,step):
        if not root_rank():return []
        checks=[]
        for name,m in rankone_modules(model):
            if not m.rank:continue
            u=m.u.cpu().double();v=m.v.cpu().double();r=m.residual.cpu().double();q=m.rank
            orth=max(float((u.T@u-torch.eye(q)).abs().max()),float((v.T@v-torch.eye(q)).abs().max()))
            rp=complement(r,u,v);leak=max(float((u.T@rp).norm()),float((rp@v).norm()))/float(rp.norm().clamp_min(1e-30))
            if orth>1e-5 or leak>1e-5:raise RuntimeError(f'joint orthogonality/leakage failed: {name} {orth} {leak}')
            block=torch.block_diag(*[b.cpu().double() for b in m.blocks]);ru=torch.linalg.qr(u,mode='reduced').R;rv=torch.linalg.qr(v,mode='reduced').R
            actual=torch.linalg.svdvals(ru@block@rv.T);union=torch.cat([torch.linalg.svdvals(b.cpu().double()) for b in m.blocks]).sort(descending=True).values
            union_error=float((actual-union).abs().max()/actual[0].clamp_min(1e-30))
            if union_error>1e-5:raise RuntimeError('extracted spectrum is not union of independent core spectra')
            offset=0
            for index,(core,b) in enumerate(zip(m.blocks,m.sizes)):
                sigma=torch.linalg.svdvals(core.cpu().double());fixed=m.fixed_spectrum[offset:offset+b].cpu().double();cap=float(m.caps[index])
                violation=float((sigma-fixed).abs().max()/cap) if self.cfg['policy']=='fixed' else max(0.,float(sigma[0]/cap-1)) if self.cfg['policy']=='capped' else 0.
                if not math.isfinite(violation) or violation>1e-5:raise RuntimeError(f'block spectrum violation {name}/{index}: {violation}')
                anchor=self.anchors[f'{name}:{index}'];left=u[:,offset:offset+b];right=v[:,offset:offset+b]
                checks.append(dict(event='block_audit',step=step,module=name,block_index=index,b=b,q=q,blocks=len(m.blocks),
                    age=step-int(m.birth_steps[index]),core_spectrum=sigma.tolist(),fixed_spectrum=fixed.tolist(),cap=cap,
                    relative_spectrum_violation=violation,union_error=union_error,orthogonality=orth,residual_leakage=leak,
                    left_angles=angle_summary(anchor['u'].double(),left),right_angles=angle_summary(anchor['v'].double(),right),
                    projection_count=int(m.projection_counts[index]),correction_sum=float(m.correction_sums[index]),
                    residual_energy=float(rp.square().sum()),effective_weight_norm=float(torch.linalg.svdvals(m.effective_weight().cpu().double())[0])))
                offset+=b
        return checks

    @torch.no_grad()
    def run(self,model,step,tolerance=1e-6):
        if step<=self.last:return ExtractionResult(False,[],{},[])
        self.last=step
        if step%32 and step!=self.cfg['end_step']:return ExtractionResult(False,[],{},[])
        started=time.perf_counter();events=[];checks=[];changes={};modules=dict(rankone_modules(model))
        dense=self.mode=='dense_reset'
        names=sorted(n for n,m in model.named_modules() if isinstance(m,nn.Linear) and n.endswith(TARGET_SUFFIXES)) if dense else sorted(modules)
        due={e['module']:e for e in self.plan if e['step']==step}
        for name in names:
            m=model.get_submodule(name);history=self.history.get(name,[]);selected=0;current=None;rejections=[]
            if root_rank():
                weight=m.weight if dense else m.projected_residual()
                if self.mode=='online' or name in due or (self.mode in ['multi','single','rank_matched'] and step%32==0):
                    current,u,s,vh=observe(weight,step)
                    available=min(self.cfg['max_rank']-(0 if dense else m.rank),min(weight.shape)-(0 if dense else m.rank)-1)
                    selected,rejections=choose_block(history,current,self.cfg,available)
                    for row in rejections:
                        if 'qualified' in row:
                            failures=[('energy',row['energy']<self.cfg['min_energy']),('gap',row['min_gap']<self.cfg['min_gap']),('mean_angle',row['worst_mean_angle']>self.cfg['mean_angle']),('max_angle',row['worst_max_angle']>self.cfg['max_angle'])]
                            row['reasons']=[label for label,bad in failures if bad]
                    if not dense and (len(m.blocks)>=self.cfg['max_blocks'] or available<4):
                        selected=0;rejections.append(dict(reason='block_or_rank_budget_exhausted'))
                    if len(history)>=3 and not selected and available<max(self.cfg['candidates']):rejections.append(dict(reason='candidate_may_exceed_remaining_rank_budget',available=available))
                    self.history[name]=(history+[current])[-3:]
                qualified=selected
                if self.mode!='online':
                    selected=due[name]['b'] if name in due else 0
                    if selected and current is not None:
                        settings={**self.cfg,'candidates':[selected]}
                        qualified,forced_checks=choose_block(history,current,settings,selected)
                        rejections+=forced_checks
                if step%32!=0:selected=0  # No new extraction at terminal non-observation step.
                header=[selected,qualified]
            else:header=[0,0]
            if dist.is_initialized():
                message=[header];dist.broadcast_object_list(message,0);header=message[0]
            selected,qualified=header
            if root_rank() and (self.mode=='online' or name in due):
                growth={}
                if self.cfg.get('lr_study') and current is not None:
                    old=self.spectral_history.get(name);sigma=float(s[0])
                    growth=dict(residual_energy=float(current['energy']),effective_weight_norm=float(torch.linalg.svdvals(m.effective_weight().cpu().double())[0]) if not dense else sigma,
                        residual_sigma_growth_per_step=(sigma-old['sigma'])/(step-old['step']) if old else None,
                        previous_observation_had_extraction=old['extracted'] if old else None)
                    self.spectral_history[name]=dict(step=step,sigma=sigma,extracted=bool(selected))
                checks.append(dict(event='extraction_observation',step=step,module=name,selected=selected,qualified_b=qualified,candidates=rejections,
                    history_count=min(4,len(history)+1),residual_top_singular=float(s[0]) if current is not None else None,**growth))
            if not selected:continue
            index=0 if dense else len(m.blocks)
            if self.mode not in ['online','dense_reset']:assert index==due[name]['block_index'] or self.mode=='rank_matched'
            if dense:
                p=m.weight;old=self.optimizer.state.pop(p,None)
                event=dict(event='dense_event_reset',step=step,module=name,b=selected,residual_reset=True,
                    age_before=float(old['step']) if old else 0,age_after=0)
            else:
                device=m.residual.device
                left=u[:,:selected].contiguous().float().to(device) if root_rank() else torch.empty(m.out_features,selected,device=device)
                right=vh[:selected].T.contiguous().float().to(device) if root_rank() else torch.empty(m.in_features,selected,device=device)
                if dist.is_initialized():dist.broadcast(left,0);dist.broadcast(right,0)
                replacements,error=m.append_block(left,right,step)
                changes.update({name+'.'+k:value for k,value in replacements.items()})
                offset=m.rank-selected;self.anchors[f'{name}:{index}']=dict(u=m.u[:,offset:].cpu().clone(),v=m.v[:,offset:].cpu().clone())
                event=dict(event='rankone_extraction',module=name,step=step,b=selected,block_size=selected,block_index=index,q=m.rank,
                    effective_weight_relative_fro_change=error,replay_qualified_b=qualified,
                    replay_stability_satisfied=qualified==selected if self.mode!='online' else True)
            events.append(event)
            self.events.append(dict(module=name,step=step,b=selected,block_index=index if self.mode=='online' else due.get(name,{}).get('block_index',index)))
            self.history[name]=[];self.cursor+=1
        if not dense:checks+=self.audit(model,step)
        self.save_plan(step)
        if root_rank():checks.append(dict(event='extraction_stage_profile',step=step,seconds=time.perf_counter()-started,matrices=len(names),events=len(events)))
        return ExtractionResult(bool(changes),events,changes,checks)
