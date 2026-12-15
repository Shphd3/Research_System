"""A0 gate on the existing eight hidden units, with frozen training-reference normalization."""
import numpy as np
import torch
import torch.nn.functional as F
from micro_panel import ROOT
from micro_network import TwoHop
from micro_score import pack,take
from micro_train import loadmatched

OUT=ROOT/'results/micro_gate_repair'
RATES=(.001,.003,.009,.0003,.018)


def hbits(routes):
    counts=np.bincount(routes,minlength=4);p=counts[counts>0]/counts.sum()
    return float(-(p*np.log2(p)).sum())


def reference_rows(n,seed,fit=1024,check=512):
    rows=np.random.default_rng(703317+seed).permutation(n)[:fit+check]
    return np.sort(rows[:fit]),np.sort(rows[fit:])


@torch.inference_mode()
def collect(model,panel,ix,meta,device,bs=64,amp=True):
    chunks=[]
    for off in range(0,len(ix),bs):
        row=take(panel,ix[off:off+bs]);x,p=pack(row,meta,device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=amp):
            _,h,_,_,_=model.prefix(x,p[:,0]+1)
        chunks.append(h.float())
    return torch.cat(chunks)


def update_policy(prob,bias):
    return (prob+bias[None]).argmax(-1)


def calibrate(fit,check,initial):
    # Replicate Qwen's unlabeled 120 update trials on two disjoint training references.
    rng=np.random.default_rng(99174);order=np.concatenate([rng.permutation(len(fit)) for _ in range(int(np.ceil(3840/len(fit))))])[:3840]
    proposals=[]
    for rate in RATES:
        b=initial.astype(np.float32).copy();b-=b.mean()
        for j in range(0,len(order),32):
            r=update_policy(fit[order[j:j+32]],b);b+=rate*np.sign(8-np.bincount(r,minlength=4));b-=b.mean()
        proposals.append((rate,b.copy(),hbits(update_policy(check,b))))
    accepted=[p for p in proposals if p[2]>1.75]
    chosen=accepted[0] if accepted else max(proposals,key=lambda p:p[2])
    return chosen,[(r,e) for r,_,e in proposals]


def matched_by_batch(routes,rows,seed,split,batch):
    result=np.empty(len(rows),np.int64)
    for j in range(0,len(rows),batch):
        rr=routes[j:j+batch];result[j:j+batch]=loadmatched(rr,rows[j:j+batch],seed,split)
        assert np.array_equal(np.bincount(rr,minlength=4),np.bincount(result[j:j+batch],minlength=4))
    return result


class NormalGate(TwoHop):
    def __init__(self,arm,seed):
        super().__init__(arm,seed)
        self.register_buffer('reference_mean',torch.zeros(256))
        self.register_buffer('reference_invstd',torch.ones(256))
        self.register_buffer('gate_bias_rate',torch.tensor(.001))

    def policy(self,raw):
        with torch.autocast(raw.device.type,enabled=False):
            x=F.layer_norm(raw.detach().float(),(raw.shape[-1],))
            x=((x-self.reference_mean)*self.reference_invstd).clamp(-8.,8.)
            hidden=F.linear(x,self.route_in.weight.float()).tanh()
            return F.linear(hidden,self.route_out.weight.float()).softmax(-1)

    def classify_route(self,feat,family,override,step,steps,generator):
        p=self.policy(feat)
        if self.arm=='G5gate':
            r=(p.detach()+self.load_bias).argmax(-1)
            chosen=p.gather(-1,r[:,None]).squeeze(-1)
            a=1.+(chosen-chosen.detach())
        else:
            if override is None:raise ValueError('Random control needs same-batch load donor')
            r=override;a=torch.ones_like(p[:,0])
        return r,a,p,p.log()

    @torch.no_grad()
    def update_bias(self,r,rate=None):
        if self.arm=='G5gate':
            v=self.gate_bias_rate if rate is None else rate
            self.load_bias.add_(v*torch.sign(len(r)/4-torch.bincount(r,minlength=4).float()))
            self.load_bias.sub_(self.load_bias.mean());self.bias_updates.add_(1)

    @torch.no_grad()
    def refit(self,raw_fit,raw_check):
        x=F.layer_norm(raw_fit.float(),(raw_fit.shape[-1],))
        self.reference_mean.copy_(x.mean(0));self.reference_invstd.copy_(x.std(0).clamp_min(.018).reciprocal())
        fp=self.policy(raw_fit).cpu().numpy();cp=self.policy(raw_check).cpu().numpy()
        before=hbits(update_policy(cp,self.load_bias.cpu().numpy()))
        (rate,b,valid_entropy),proposals=calibrate(fp,cp,self.load_bias.cpu().numpy())
        self.load_bias.copy_(torch.as_tensor(b,device=self.load_bias.device));self.gate_bias_rate.fill_(rate)
        return dict(rate=rate,before_bits=before,after_bits=valid_entropy,rates={str(k):v for k,v in proposals},
                    bias=b.tolist(),fit_policy_unique=len(np.unique(fp,axis=0)),check_policy_unique=len(np.unique(cp,axis=0)))
