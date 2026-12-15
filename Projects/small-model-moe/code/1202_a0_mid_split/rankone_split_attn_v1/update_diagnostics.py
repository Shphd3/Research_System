"""Sample actual decoder updates before extraction and fixed-input prediction drift."""
import time

import torch
import torch.nn.functional as F

from rankone import RankOneLinear
from dense_lr import FAMILIES


class UpdateDiagnostics:
    def __init__(self, model, inputs, amp):
        self.model,self.inputs,self.amp=model,inputs,amp
        self.modules={n:m for n,m in model.named_modules() if n.startswith('layers.')
                      and n.rsplit('.',1)[-1] in FAMILIES}

    @torch.no_grad()
    def log_probabilities(self):
        training=self.model.training
        self.model.eval()
        try:
            with self.amp():
                logits=self.model(self.inputs)
            return F.log_softmax(logits.float(),dim=-1)
        finally:
            self.model.train(training)

    @torch.no_grad()
    def before(self):
        self.started=time.perf_counter()
        self.weights={}
        self.extracted={}
        for n,m in self.modules.items():
            if isinstance(m,RankOneLinear):
                self.weights[n]=m.effective_weight().clone()
                self.extracted[n]=m.tau*(m.u@m.v.T)
            else:
                self.weights[n]=m.weight.detach().float().clone()
        self.old_logp=self.log_probabilities()

    @torch.no_grad()
    def after(self, step, grad_norm):
        rows=[]
        update_sq,weight_sq=0.,0.
        for n,m in self.modules.items():
            old=self.weights[n]
            new=m.effective_weight() if isinstance(m,RankOneLinear) else m.weight.detach().float()
            delta=float((new-old).square().sum())
            norm=float(old.square().sum())
            update_sq+=delta;weight_sq+=norm
            row=dict(event='matrix_update',step=step,module=n,
                     relative_weight_update=(delta/max(norm,1e-30))**.5)
            if isinstance(m,RankOneLinear):
                old_e=self.extracted[n];new_e=m.tau*(m.u@m.v.T)
                row['relative_extracted_update']=float((new_e-old_e).norm()/old_e.norm().clamp_min(1e-30))
            rows.append(row)
        new_logp=self.log_probabilities()
        kl=float((self.old_logp.exp()*(self.old_logp-new_logp)).sum(-1).mean())
        rows.append(dict(event='update_diagnostics',step=step,
            relative_decoder_update=(update_sq/max(weight_sq,1e-30))**.5,
            prediction_kl=max(0.,kl),unclipped_grad_norm=float(grad_norm),
            diagnostic_seconds=time.perf_counter()-self.started,
            scope_count=len(self.modules),probe_tokens=self.inputs.numel(),
            before_extraction=True))
        del self.weights,self.extracted,self.old_logp
        return rows
