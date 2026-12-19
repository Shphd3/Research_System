"""Single-head R4 / D4 and paired readouts. Metadata never enters training."""
import hashlib
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from data import CODE

sys.path.append(str(Path(__file__).resolve().parents[1]/"1205_looped_layer_exp1"))
from experiment1 import Config, LoopedTransformer

POS=CODE.tolist()
class Model(LoopedTransformer):
    def __init__(self,seed,arm):
        torch.manual_seed(100000+seed)
        super().__init__(Config(vocab_size=71,d_model=96,context=45,ff_mult=2,eot_token=0,document_mask=False))
        if arm=="D":
            self.extra=nn.ModuleList(LoopedTransformer(self.cfg).layer for _ in range(3))
        self.register_buffer("causal",torch.ones(45,45,dtype=torch.bool).tril()[None,None],persistent=False)
        self.register_buffer("positions",torch.arange(45),persistent=False)
        assert sum(p.numel() for p in self.parameters())== (314592 if arm=="D" else 92256)

    def layers(self):
        return [self.layer,*self.extra] if hasattr(self,'extra') else [self.layer]*4

    def forward(self,x,history=False):
        h=self.tok_emb(x)+self.pos_emb(self.positions)
        states=[h]
        for block in self.layers():
            h=block(h,self.causal)
            if history:
                states.append(h)
        logits=self.head(self.ln_o(h[:,-1]))
        return (logits,states) if history else logits

    def digest(self):
        h=hashlib.sha256()
        for p in self.parameters():
            h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()

def dataset(d,device):
    return {k:torch.as_tensor(v,device=device,dtype=torch.long) for k,v in d.items()}

def prefix_masks(x,s):
    """Take the mean score of each branch. Ties go to earliest record."""
    first=x[:,2:33:8]==x[:,2:3]
    assert first.shape[1]==4
    a=(s*first).sum(1)
    b=(s*(~first)).sum(1)
    group=first==(a>=b)[:,None]
    idx=s.argsort(dim=1,descending=True,stable=True)[:,:2]
    flat=torch.zeros_like(first).scatter_(1,idx,True)
    wrong=first==(a<=b)[:,None]
    arbitrary=(torch.arange(4,device=s.device)<2)[None]==(s[:,:2].sum(1)>=s[:,2:].sum(1))[:,None]
    return dict(G=group,F=flat,M=wrong,S=arbitrary)

def pick(mask,s):
    return s.masked_fill(~mask,-torch.inf).argmax(-1)

def fourth_cache(model,states):
    layer=model.layers()[-1]
    h=states[3]
    u=layer.ln_a(h)
    return h[:,-1],layer.w_k(u),layer.w_v(u),layer.w_q(u[:,-1])

def score(q,k):
    return torch.bmm(q,k.transpose(1,2))/math.sqrt(96.)

def last_logits(model,cache,q=None,mask=None):
    """Read all original positions except the two discarded codes. q: [B,M,96]."""
    h,k,v,original=cache
    layer=model.layers()[-1]
    s=score(original[:,None] if q is None else q,k)
    if mask is not None:
        s[:,:,POS]=s[:,:,POS].masked_fill(~mask[:,None],-torch.inf)
    m=h[:,None]+layer.w_o(torch.bmm(s.softmax(-1),v))
    end=m+layer.w_2(F.gelu(layer.w_1(layer.ln_m(m))))
    return s[:,:,POS],model.head(model.ln_o(end))

def all_scores(model,states):
    result=[]
    for h,block in zip(states,model.layers()):
        u=block.ln_a(h)
        result.append(score(block.w_q(u[:,-1:]),block.w_k(u))[:,0,POS])
    return result

def smoke_tests(model,x,y):
    model.eval()
    with torch.no_grad():
        orig,states=model(x,True)
        if not hasattr(model,'extra'):
            assert torch.allclose(orig,LoopedTransformer.forward(model,x,4)[:,-1],rtol=0,atol=1.e-5)
        cache=fourth_cache(model,states)
        scores=all_scores(model,states)
        s,replay=last_logits(model,cache)
        delta=float((orig-replay[:,0]).abs().max())
        assert delta<=1.e-5 and torch.equal(orig.argmax(1),replay[:,0].argmax(1))
        assert torch.equal(s[:,0].argmax(1),scores[-1].argmax(1))
        assert torch.allclose(F.cross_entropy(orig,y),-orig.log_softmax(-1).gather(1,y[:,None]).mean())
        third=torch.tensor([[9.,0,6,8],[9.,7,8,0],[0.,1,9,8]],device=x.device)
        xx=x[:3].clone()
        xx[:,2:33:8]=torch.tensor([15,15,16,16],device=x.device)
        sf=torch.tensor([[1.,0,4,2]],device=x.device).expand(3,-1)
        masks=prefix_masks(xx,third)
        assert pick(masks['G'],sf).tolist()==[2,0,2]
        assert pick(masks['F'],sf).tolist()==[3,2,2]
        assert torch.equal(pick(prefix_masks(x,scores[-1])['F'],scores[-1]),scores[-1].argmax(-1))
        # Independent direct masked fourth block versus held-cache readout.
        mask=prefix_masks(x,scores[2])['G']
        full=model.causal.expand(len(x),1,45,45).clone()
        full[:,0,-1,POS]=mask
        ref=model.head(model.ln_o(model.layers()[-1](states[3],full)[:,-1]))
        masked=last_logits(model,cache,mask=mask)[1][:,0]
        md=float((ref-masked).abs().max())
        assert md<=1.e-5 and torch.equal(ref.argmax(1),masked.argmax(1))
        return dict(max_diff=delta,masked_diff=md,examples=3)

@torch.no_grad()
def curve(model,d):
    model.eval()
    counts=[]
    for i in range(0,len(d['x']),256):
        x,y,t=[d[key][i:i+256] for key in ('x','y','target')]
        logits,states=model(x,True)
        group=prefix_masks(x,all_scores(model,states)[2])['G']
        counts.append(torch.stack([group.gather(1,t[:,None]).sum(),(logits.argmax(1)==y).sum(),
                                   F.cross_entropy(logits,y,reduction='sum')]))
    group,acc,ce=(torch.stack(counts).sum(0)/len(d['x'])).tolist()
    model.train()
    return dict(group=group,answer=acc,ce=ce)

def pair_rate(values):
    return float(np.asarray(values).reshape(-1,2,4).all(1).mean())

def summarize_readout(df):
    out={}
    for arm in ['G','F','O','M','S','raw']:
        retained=df[arm+'_retain'].astype(bool)
        hit=df[arm+'_row']==df.target
        correct=df[arm+'_pred']==df.y
        assert not (hit & ~retained).any()
        out[arm]=dict(R=float(retained.mean()),hit=float(hit.mean()),n=int(hit.sum()),
                      F_in=float(hit[retained].mean()) if retained.any() else None,
                      answer=float(correct.mean()),ce=float(df[arm+'_ce'].mean()),
                      both=pair_rate(correct),both_hit=pair_rate(hit),
                      tie=float(df[arm+'_tie'].mean()))
    g=df.G_row==df.target
    f=df.F_row==df.target
    gain=int((g&~f).sum())
    loss=int((f&~g).sum())
    d2=(gain-loss)/len(df)
    assert abs(d2-(out['G']['R']*(out['G']['F_in'] or 0)-out['F']['hit']))<1.e-10
    out.update(n=len(df),d2=d2,win=gain,lost=loss,ce_gain=out['F']['ce']-out['G']['ce'],
               alias_deltas=[float((g[df.alias==a].mean()-f[df.alias==a].mean())) for a in range(2)])
    for col in ['target','alias','template']:
        out[col+'_strata']={str(key):dict(n=len(v),G=float((v.G_row==v.target).mean()),
            F=float((v.F_row==v.target).mean()),G_ans=float((v.G_pred==v.y).mean()),
            F_ans=float((v.F_pred==v.y).mean())) for key,v in df.groupby(col)}
    out['adjacent']={str(t+1):{a:float((df[f'{a}_{t+1}']==df.target).mean()) for a in 'GF'} for t in [0,1]}
    return out

@torch.no_grad()
def readout(model,d):
    model.eval()
    rows=[]
    for i in range(0,len(d['x']),256):
        z={k:v[i:i+256] for k,v in d.items()}
        x,y,t=z['x'],z['y'],z['target']
        orig,states=model(x,True)
        scores=all_scores(model,states)
        cache=fourth_cache(model,states)
        info={k:z[k] for k in ('branch','obj','other','alias','template','table','target','opposite','y','rare')}
        j=torch.arange(len(x),device=x.device)
        for loop,s in enumerate(scores):
            for p in range(4):
                info[f's{loop+1}_{p}']=s[:,p]
        for u in (0,1):
            masks=prefix_masks(x,scores[u])
            for arm in 'GF':
                info[f'{arm}_{u+1}']=pick(masks[arm],scores[u+1])
        masks=prefix_masks(x,scores[2])
        branches=x[:,2:33:8]
        masks.update(O=branches==branches[j,t,None],raw=torch.ones_like(masks['G']))
        info['tie3']=((scores[2].sort(dim=1).values[:,1])==(scores[2].sort(dim=1).values[:,2]))
        info['tie_group']=((scores[2]*masks['G']).sum(1)==(scores[2]*~masks['G']).sum(1))
        for arm,mask in masks.items():
            assert (mask.sum(1)==(4 if arm=='raw' else 2)).all()
            s=scores[3].masked_fill(~mask,-torch.inf)
            pred=orig if arm=='raw' else last_logits(model,cache,mask=mask)[1][:,0]
            lp=pred.log_softmax(1)
            info[arm+'_mask']=(mask * torch.tensor([1,2,4,8],device=x.device)).sum(1)
            info[arm+'_row']=s.argmax(1)
            info[arm+'_tie']=(s==s.amax(1,keepdim=True)).sum(1)>1
            info[arm+'_retain']=mask[j,t]
            info[arm+'_pred']=pred.argmax(1)
            info[arm+'_ce']=-lp[j,y]
            info[arm+'_opp_logp']=lp[j,x[:,POS][j,z['opposite']]]
        rows.append(pd.DataFrame({key:v.cpu().numpy() for key,v in info.items()}))
    frame=pd.concat(rows,ignore_index=True)
    same=frame.G_mask==frame.F_mask
    assert (frame.G_row[same]==frame.F_row[same]).all()
    assert (frame.G_ce[same]==frame.F_ce[same]).all()
    assert np.isfinite(frame.to_numpy(dtype=float)).all()
    return frame,summarize_readout(frame)

