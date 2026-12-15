"""Checkpointable exact dense observations and causal single-event plan generation."""
import json
import os
import time
from pathlib import Path
import torch
import torch.distributed as dist
from rankone import TARGET_SUFFIXES,ExtractionResult
from subspace_extraction import choose_block


class DenseDynamicsObserver:
    def __init__(self,cfg,model):
        self.cfg=cfg;self.history={};self.events=[];self.last=-1
        self.out=Path(cfg['output']);self.out.mkdir(parents=True,exist_ok=True)

    def state_dict(self):return dict(cfg=self.cfg,history=self.history,events=self.events,last=self.last)

    def load_state_dict(self,state):
        if state['cfg']!=self.cfg:raise ValueError('dense observation settings changed on resume')
        self.history=state['history'];self.events=state['events'];self.last=state['last']

    @torch.no_grad()
    def run(self,model,step,tolerance=1e-6):
        if step<=self.last:return ExtractionResult(False,[],{},[])
        rank=dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        regular=step%32==0
        fine=any(lo<=step<=hi and step%8==0 for lo,hi in self.cfg['fine_windows'])
        if not regular and not fine and step!=3576:return ExtractionResult(False,[],{},[])
        self.last=step
        if rank:return ExtractionResult(False,[],{},[])
        started=time.perf_counter();features={};done={e['module'] for e in self.events}
        for name,module in model.named_modules():
            if not isinstance(module,torch.nn.Linear) or not name.endswith(TARGET_SUFFIXES):continue
            weight=module.weight.detach().float().cpu();u,s,vh=torch.linalg.svd(weight,full_matrices=False)
            reconstructed=(u*s)@vh;error=float((reconstructed-weight).norm()/weight.norm().clamp_min(1e-12))
            if error>1e-5:raise RuntimeError(f'dense observation SVD reconstruction error: {error}')
            features[name]=dict(w=weight.cpu(),u=u[:,:128].cpu(),v=vh[:128].T.contiguous().cpu(),s=s.cpu(),svd_error=error)
            if regular and name not in done:
                point=dict(step=step,u=u[:,:33].cpu(),v=vh[:33].T.contiguous().cpu(),s=s[:33].cpu(),energy=s.square().sum().cpu())
                hist=self.history.get(name,[]);b,evidence=choose_block(hist,point,self.cfg['stability'],min(weight.shape)-1)
                if b:self.events.append(dict(module=name,step=step,b=b,qualification=evidence[-1],past_observation_steps=[x['step'] for x in hist]))
                else:self.history[name]=(hist+[point])[-3:]
        if len(features)!=56:raise RuntimeError('dense observation matrix count mismatch')
        path=self.out/f'step_{step:08d}.pt';temporary=path.with_suffix('.tmp')
        torch.save(dict(step=step,tokens=step*2097152,features=features,regular=regular),temporary);os.replace(temporary,path)
        plan=dict(version=1,locked=step==3576,reference=self.cfg['reference'],source_checkpoint=self.cfg['source_checkpoint'],
            settings=self.cfg['stability'],events=sorted(self.events,key=lambda e:(e['step'],e['module'])),
            observation_interval=32,complete_through_step=step,uses_future_loss=False)
        target=self.out.parent/'event_plan.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(plan,indent=2)+'\n');os.replace(tmp,target)
        return ExtractionResult(False,[],{},[dict(event='dense_observation',step=step,path=str(path),
            regular=regular,events_found=len(self.events),observation_seconds=time.perf_counter()-started,
            max_svd_error=max(f['svd_error'] for f in features.values()))])
