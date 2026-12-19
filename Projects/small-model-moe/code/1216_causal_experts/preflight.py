"""Run candidate recipes through real-size random BF16 shape and prefix checks."""
from util import HERE, json, sha
from train import init_model,align_operator_gradient
from risk import components,parse
import torch,sys

def check(stage):
    spec=json.load(open(HERE/'recipes'/(stage+'.json')))
    seeds=spec['seeds']; seen=set()
    for arm in sum(spec['queues'],[]):
        assert arm not in seen;seen.add(arm)
        w=spec.get('dim',256)
        vocab=spec.get("vocab",16384 if spec.get("data")=="corpus_scale" else 8192)
        cfg=dict(arch=dict(arm=arm,vocab=vocab,dim=w,rank=spec.get('rank',w//2),
                 heads=spec.get("heads",4),layers=spec.get('layers',4),span=256),seed=seeds[0],weight_decay=.1,betas=[.9,.95],lr=spec.get('lr',.002))
        d=torch.device('cuda')
        m,optimizer=init_model(cfg,d)
        m.eval()
        x=torch.randint(0,vocab,(4,256),device=d)
        x[:,100:170]=x[:,:70]
        y=x.roll(-1,1)
        with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
            pred=m.predict(x)
            v=x.clone();v[:,147:]=(v[:,147:]+64)%vocab
            changed=m.predict(v)
            pos=x.new_full((4,),146)
            torch.testing.assert_close(m.distribution(pred,x,pos),m.distribution(changed,v,pos),atol=1.e-6,rtol=1.e-6)
            all_p=m.distribution(pred,x,pos)
            assert torch.max((all_p.sum(-1)-1).abs())<1.e-5
            torch.testing.assert_close(m.target(pred,x,y)[:,146].exp(),all_p[:,0].gather(1,y[:,146:147])[:,0],atol=1.e-6,rtol=1.e-6)
        m.train()
        with torch.autocast('cuda',torch.bfloat16):
            if arm.startswith('risk_'):
                kind,coeff,sub=parse(arm)
                if sub.startswith('matchup_'):
                    from align_loss import parse as read_alignment,components as aligned_loss
                    guide=read_alignment(sub)
                    l,term=aligned_loss(m,x,y,guide)
                    loss=l.mean()+coeff*l.square().mean()/8.+guide['coefficient']*term
                elif sub.startswith('coach_'):
                    from coach import parse as read_guide,components as supervised
                    guide=read_guide(sub)
                    l,terms=supervised(m,x,y,guide)
                    loss=l.mean()+coeff*l.square().mean()/8.+sum(guide[k]*terms[k] for k in ('router','expert'))
                else:
                    l,aux=components(m,x,y,kind)
                    loss=l.mean()+coeff*aux.mean()
            else:loss=-m.target(m.predict(x),x,y).mean()
            if getattr(m,'fair_aux',None) is not None:loss=loss+.01*m.fair_aux
            if getattr(m,'forecast_aux',None) is not None:loss=loss+m.forecast_coef*m.forecast_aux
        loss.backward()
        assert torch.isfinite(loss)
        unchanged=[]
        for k,p in m.named_parameters():
            # Fixed random encoders are detached. In the prior-only control
            # neither the evidence projector nor its dictionary affects the loss.
            prior_only=(getattr(m,'evidence_rule',None)=='prior' and k in ('evidence_basis','evidence_proj'))
            fixed=(getattr(m,'feature_mode',None)=='fixed' and k=='evidence_basis')
            if prior_only or fixed:
                if fixed:assert not p.requires_grad,(arm,k)
                assert p.grad is None,(arm,k)
                unchanged.append((k,p,p.detach().clone()))
            else:
                assert p.grad is not None and torch.isfinite(p.grad).all(),(arm,k)
        align_operator_gradient(m)
        optimizer.step()
        for k,p,w in unchanged:
            assert torch.equal(p,w),(arm,k,'unselected or fixed parameter changed')
        print(arm,sum(p.numel() for p in m.parameters()),float(loss.detach()),flush=True)
    print('verified',stage,len(seen))
if __name__=='__main__':check(sys.argv[1])
