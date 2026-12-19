"""Projection on *actual AdamW increments*, after second moments and decay.

During the earlier phase the model saw the input distribution. At the switch
derive a small basis from those inputs alone. For fixed scores and features,
all W2 matter through W2.reshape(EH,D). No labels or family index are used.
"""
from universal import *
import torch
from subspace import response, basis, project_

class Preserve:
    @torch.no_grad()
    def __init__(self,c,m,d,dst):
        t0=time.monotonic()
        g=c['guard']
        assert g.keys()<={'mode','rank','tokens','samples','seed','strength'}
        method,k=g['mode'],g['rank']
        self.k=k;self.strength=float(g.get('strength',1.))
        self.apply_tokens=g.get('tokens','prior')
        assert self.apply_tokens in ('prior','all')
        self.before=m.expert_w2.detach().clone()
        self.tokens=m.tok_emb.weight.detach().clone()
        self.reader=m.expert_w1.detach().clone()
        seq=d['x'][:d['warm']].flatten(0,1)
        # Recomputed solely from the input stream preceding this update.
        ids=torch.unique(seq)
        keep=torch.zeros(len(self.tokens),device=seq.device,dtype=torch.bool)
        keep[ids]=True
        self.keep=keep[:,None]
        n=g.get('samples',4096) if k else 0
        self.mode=method
        self.freeze_first=c['fork']['scales'].get('expert_w1',
                  c['fork']['scales'].get('experts',c['fork']['scales'].get('all',1.)))==0.
        self.U=None
        audit=dict(method=method,old_tokens=int(keep.sum()),training_positions=seq.numel(),
                   old_count=seq.size(0),samples=n,k=k,sequence_hash=digest(ids.cpu().numpy()),
                   tokens=self.apply_tokens,first_fixed=self.freeze_first,strength=self.strength)
        if k:
            seed=g.get('seed',c['world'])
            rng=np.random.default_rng([seed,171216])
            start=d['base']*c['batch']
            ix=start+rng.choice(len(seq)-start,n,replace=False)
            positions=torch.from_numpy(ix).to(seq.device)
            assert start<=int(positions.min()) and int(positions.max())<d['warm']*c['batch']
            was=m.training;m.eval()
            rows=[]
            for j in range(0,n,256):
                with torch.autocast('cuda',torch.bfloat16,enabled=c['bf16']):
                    out=m(seq.index_select(0,positions[j:j+256]),last=True,trace=True)
                    rows.append(response(out['expert_input'][:,-1],out['weights'][:,-1],m.expert_w1).float())
            m.train(was)
            z=torch.cat(rows).cpu()
            U,s=basis(z,k,method,seed=seed)
            assert U.shape==(m.experts*m.hidden,k)
            torch.testing.assert_close(U.T@U,torch.eye(k,dtype=U.dtype),atol=1.e-8,rtol=1.e-8)
            self.U=U.to(self.before).contiguous()
            energy=z.double().square().sum().item()/n
            assert energy>0 and float(s.sum()/energy)<=1.0000001
            audit.update(spectrum=s.tolist(),fraction=float(s.sum()/energy),energy=energy,
                         response=digest(z.numpy()),rows=digest(ix),basis=digest(self.U.cpu().numpy()),
                         projection_mac_step=2*self.before.numel()*k,stored_basis=self.U.numel())
        else:assert method=='none'
        torch.cuda.synchronize()
        audit['calibration_sec']=time.monotonic()-t0
        save(dst/'preserve.json',audit)

    @torch.no_grad()
    def apply(self,m):
        if self.apply_tokens=='prior':
            p=m.tok_emb.weight
            p.copy_(torch.where(self.keep,self.tokens,p))
        if self.k:
            project_(m.expert_w2,self.before,self.U,self.strength)

    @torch.no_grad()
    def verify(self,m,dst):
        emb=m.tok_emb.weight
        drift=torch.where(self.keep,emb-self.tokens,0.).norm().item()
        if self.apply_tokens=='prior':assert drift==0.
        if self.freeze_first:assert torch.equal(m.expert_w1,self.reader)
        delta=(m.expert_w2-self.before).flatten(0,1)
        orth=(self.U.T@delta).norm().item() if self.k else None
        if self.k and self.strength==1.:
            assert orth<1e-5*(1.+delta.norm().item()),orth
        save(dst/'preserve_end.json',dict(prior_embedding_shift=drift,embedding_shift=(emb-self.tokens).norm().item(),
               first_shift=(m.expert_w1-self.reader).norm().item(),second_shift=delta.norm().item(),projected_shift=orth))

