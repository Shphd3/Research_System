"""Answer-site counterfactuals using the actual independently normalized trained lower branch."""
from types import SimpleNamespace
import sys
import pandas as pd,torch
from torch.nn import functional as F
from b_model import select,batch
from b_weather import run
from b_synthetic import SAE
from a_dual import load_true_tail_probe
from a_data import TOK
from b_panels import B

class DualWeather:
    def __init__(self,s):
        self.s=s;self.model=load_true_tail_probe(s);self.device=self.model.device
        self.r=SimpleNamespace(gated=False,tokenizer=TOK);self.full=13;self.layers=(13,)
        self.sae=SAE().to(self.device)
        pack=torch.load(B/f'dualactual_seed{s}/fresh_SAE_L13.pt',weights_only=True)
        self.sae.load_state_dict(pack['state']);self.mu=pack['mean'].cuda();self.rms=pack['rms'].cuda();self.err=[]
    def score(self,seq,opt,stats=False,patch=None):
        ids,lens=batch(seq,self.device);n,t=ids.shape
        def edit(l,b,x,rope,q,k,v,write):
            if patch is None or l!=patch[0]:return write
            z=write.clone();rr=torch.arange(n,device=z.device)
            z[rr,lens-1]=(z[rr,lens-1].float()+patch[1]).to(write.dtype)
            return z
        end,tr=self.model.forward_features(ids,positions=(lens-1)[:,None],capture=(13,) if stats else (),hook=edit if patch else None)
        logits=F.linear(end[:,0].float(),self.model.fp32_head);p=logits.gather(1,torch.tensor(opt,device=logits.device))
        score=(p[:,0]-p[:,1]).tolist()
        if not stats:return score
        item=tr[13];q,k,v=item['tail']
        query=select(q.transpose(1,2),lens)
        scores=torch.einsum('bhd,bhtd->bht',query.float(),k.repeat_interleave(2,1).float())/q.shape[-1]**.5
        scores=scores.masked_fill(torch.arange(t,device=ids.device)[None,None,:]>=lens[:,None,None],-torch.inf)
        tail=item['tail_write'].float();y=select(tail,lens);zz,rc=self.sae((y-self.mu)/self.rms)
        err=y-(rc*self.rms+self.mu);self.err.extend([dict(l0=float(c),relative_sse=float(a/b.clamp_min(1.e-12))) for a,b,c in zip(err.square().sum(-1),(y-self.mu).square().sum(-1),(zz!=0).sum(-1))])
        return score,{'native_mass':scores.softmax(-1).cpu().numpy(),'nonfirst_mass':scores[:,:,1:].softmax(-1).cpu().numpy(),('write',13):y,('res',13):tail}
if __name__=='__main__':
    seed=int(sys.argv[1]);r=DualWeather(seed);key=f'dual06_{seed}';run(key,r)
    base=pd.read_csv(B/f'weather_{key}_scores.csv')[['id','probe','variant']]
    pd.concat([base,pd.DataFrame(r.err)],axis=1).to_csv(B/f'weather_{key}_SAE_domain_transfer.csv',index=False)
