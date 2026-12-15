"""Experimental learnable low-rank cores and checkpointable subspace monitoring."""
import math
import time
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from rankone import RankOneLinear, GeometryAdamW, ExtractionResult, TARGET_SUFFIXES, complement, rankone_modules


class CoreLinear(RankOneLinear):
    def __init__(self, weight, bias=None):
        super().__init__(weight, bias)
        self.core = nn.Parameter(torch.empty(0, 0, device=weight.device, dtype=torch.float32))

    def effective_weight(self):
        r = self.projected_residual()
        return r if self.rank == 0 else self.u @ self.core @ self.v.T + r

    def forward(self, x):
        return F.linear(x, self.effective_weight(), self.bias)

    @torch.no_grad()
    def append_block(self, left, right):
        before = self.effective_weight().clone()
        r = self.projected_residual().clone()
        q = self.rank
        b = left.shape[1]
        for _ in range(2):
            left = left - self.u @ (self.u.T @ left)
            right = right - self.v @ (self.v.T @ right)
        left = torch.linalg.qr(left.float(), mode='reduced').Q
        right = torch.linalg.qr(right.float(), mode='reduced').Q
        newcore = self.core.new_zeros(q+b, q+b)
        newcore[:q, :q] = self.core
        newcore[q:, q:] = left.T @ r @ right
        old = {k:getattr(self,k) for k in ['u','v','core']}
        self.u = nn.Parameter(torch.cat([self.u,left],1))
        self.v = nn.Parameter(torch.cat([self.v,right],1))
        self.core = nn.Parameter(newcore)
        self.residual.copy_(complement(r,self.u,self.v))
        if self.rank == self.max_rank:self.residual.zero_()
        error = float((self.effective_weight()-before).norm()/before.norm().clamp_min(1e-30))
        if not math.isfinite(error) or error > 2e-5:
            raise RuntimeError(f'core extraction weight continuity failed: {error}')
        return {k:(old[k],getattr(self,k)) for k in old}, error


def convert_core(model):
    names=[]
    for name,module in list(model.named_modules()):
        if isinstance(module,nn.Linear) and name.endswith(TARGET_SUFFIXES):
            parent,leaf=name.rsplit('.',1)
            setattr(model.get_submodule(parent),leaf,CoreLinear(module.weight,module.bias));names.append(name)
    assert len(names)==len(model.layers)*len(TARGET_SUFFIXES)
    return names


class CoreAdamW(GeometryAdamW):
    def _new_state(self,name,parameter):
        state=super()._new_state(name,parameter)
        if name.endswith('.core'):
            state['age']=torch.zeros_like(parameter,dtype=torch.int64)
        return state

    def _decay(self,name,parameter):
        return 0.0 if name.endswith('.core') else super()._decay(name,parameter)

    def on_extraction(self,replacements):
        super().on_extraction({k:v for k,v in replacements.items() if not k.endswith('.core')})
        for name,(old,new) in replacements.items():
            if not name.endswith('.core') or name not in self.state:continue
            state=self.state[name];q=old.shape[0]
            for field in ['exp_avg','exp_avg_sq','age']:
                padded=torch.zeros_like(new,dtype=state[field].dtype)
                padded[:q,:q]=state[field]
                state[field]=padded


def angle_summary(a,b):
    s=torch.linalg.svdvals(a.T@b).clamp(0,1)
    angles=torch.rad2deg(torch.acos(s))
    return float(angles.mean()),float(angles.max())


def choose_block(history,current,settings,available):
    """Return the smallest qualified complete leading block, with rejection evidence."""
    rows=[]
    if len(history)<3:return 0,[dict(reason='insufficient_history',observations=len(history)+1)]
    for b in settings['candidates']:
        if b>available or b>=len(current['s']):continue
        energy=float(current['s'][:b].square().sum()/current['energy'].clamp_min(1e-30))
        gaps=[float((x['s'][b-1]-x['s'][b])/x['s'][b-1].clamp_min(1e-30)) for x in history+[current]]
        angles=[angle_summary(old[side][:,:b],current[side][:,:b]) for old in history for side in ['u','v']]
        mean=max(x[0] for x in angles);maximum=max(x[1] for x in angles)
        passed=(energy>=settings['min_energy'] and min(gaps)>=settings['min_gap'] and
                mean<=settings['mean_angle'] and maximum<=settings['max_angle'])
        rows.append(dict(b=b,energy=energy,min_gap=min(gaps),worst_mean_angle=mean,worst_max_angle=maximum,qualified=passed))
        if passed:return b,rows
    return 0,rows


class SubspaceScheduler:
    def __init__(self,cfg,model):
        self.settings=dict(cfg['subspace']);self.history={};self.initial_ranks={};self.last_step=-1

    def state_dict(self):
        return dict(version=1,settings=self.settings,history=self.history,initial_ranks=self.initial_ranks,last_step=self.last_step)

    def load_state_dict(self,state):
        if state['settings']!=self.settings:raise ValueError('subspace scheduler settings changed on resume')
        self.history=state['history'];self.initial_ranks=state['initial_ranks'];self.last_step=state['last_step']

    @torch.no_grad()
    def run(self,model,step,tolerance):
        if step<=self.last_step:raise ValueError('subspace scheduler step repeated')
        self.last_step=step
        for name,module in rankone_modules(model):self.initial_ranks.setdefault(name,module.rank)
        if step%self.settings['interval']!=0:return ExtractionResult(False,[],{},[])
        distributed=dist.is_available() and dist.is_initialized();rank=dist.get_rank() if distributed else 0
        events=[];checks=[];replacements={}
        for name,module in rankone_modules(model):
            available=min(module.max_rank-module.rank,self.settings['max_added_rank']-(module.rank-self.initial_ranks[name]))
            if available<=0:continue
            started=time.perf_counter();device=module.residual.device;selected=0;candidate_rows=[]
            if rank==0:
                residual=module.projected_residual().float()
                u,s,vh=torch.linalg.svd(residual,full_matrices=False)
                if not torch.isfinite(s).all():raise RuntimeError('non-finite residual spectrum')
                if self.settings['policy']=='threshold':
                    selected=min(int((s>=module.tau*(1-tolerance)).sum()),available,self.settings['max_block'])
                else:
                    keep=min(len(s),max(self.settings['candidates'])+1)
                    current=dict(step=step,u=u[:,:keep].cpu(),v=vh[:keep].T.contiguous().cpu(),s=s[:keep].cpu(),energy=s.square().sum().cpu())
                    hist=self.history.get(name,[])
                    selected,candidate_rows=choose_block(hist,current,self.settings,available)
                    self.history[name]=[] if selected else (hist+[current])[-3:]
                leading=float(s[0]);next_sigma=float(s[selected]) if selected<len(s) else 0.
                header=torch.tensor([selected,leading,next_sigma],device=device)
            else:header=torch.empty(3,device=device)
            if distributed:dist.broadcast(header,0)
            selected=int(header[0]);oldq=module.rank
            error=0.
            if selected:
                left=u[:,:selected].contiguous() if rank==0 else torch.empty(module.out_features,selected,device=device)
                right=vh[:selected].T.contiguous() if rank==0 else torch.empty(module.in_features,selected,device=device)
                if distributed:dist.broadcast(left,0);dist.broadcast(right,0)
                changes,error=module.append_block(left,right)
                replacements.update({name+'.'+k:v for k,v in changes.items()})
                for i in range(selected):
                    events.append(dict(event='rankone_extraction',step=step,module=name,expert_index=oldq+i,
                        reason='core_'+self.settings['policy'],block_size=selected,
                        effective_weight_relative_fro_change=error,svd_seconds=0.,**module.diagnostics()))
            checks.append(dict(event='rankone_check',step=step,module=name,policy=self.settings['policy'],
                directions_extracted=selected,pre_sigma=float(header[1]),final_sigma=float(header[2]),
                final_sigma_over_tau=float(header[2]/module.tau),exact_svd_calls=1,
                effective_weight_relative_fro_change=error,candidates=candidate_rows,
                check_seconds=time.perf_counter()-started,**module.diagnostics()))
        return ExtractionResult(bool(replacements),events,replacements,checks)
