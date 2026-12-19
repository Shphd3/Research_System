from matrix import *
from refine import attach
from functional import support_loss
import pytest

def plain(m,x):
    t=m.tok_emb(x)+m.pos_emb
    f=m.fine_block(t,attn_mask=m._window_mask)
    g=m._pool_blocks(f)
    for block in m.coarse_blocks:g=block(g)
    return torch.cat([g.new_zeros(len(x),1,m.dim),g],dim=1)[:,m._up_idx]

@pytest.mark.parametrize("tag",["u35n","u35b","u30p"])
def test_compare(tag):
    for _,c in list(jobs(read(HERE/'recipes'/(tag+'.json')),True))[1:9]:
        if tag=='u30p' and c['label']!='sample16':continue
        torch.manual_seed(783)
        m=build(c['arch'])
        x=torch.randint(0,m.vocab,(5,m.span))
        y=torch.randint(0,m.vocab,(5,))
        z=m(x,last=True,trace=True)
        attach(m,c)
        raw=m(x,last=True,trace=True)
        torch.testing.assert_close(z['logits'],raw['logits'],atol=0,rtol=0)
        with torch.no_grad():m.refine.back.weight.normal_(0,.01)
        o=m(x,last=True,trace=True)
        diff=o['refinement']
        r=o['original_read']
        h=o['merged']+r
        assert torch.equal(plain(m,x),o['coarse'])
        s=m.flow
        # Independent recomposition without calling the trained expert bank helper
        rc=('value' in s or s=='all')
        gc=('gate' in s or s=='all')
        wc=('write' in s or s=='all')
        a=m.dec_moe_norm(r+diff*rc)
        w=m._compute_inside_router(m.dec_moe_norm(h+diff*gc),o['coarse'])[0]
        ragged=F.gelu(torch.einsum('btd,edh->bteh',a,m.expert_w1))
        de=torch.einsum('bteh,ehd,bte->btd',ragged,m.expert_w2,w)
        H=h+diff*wc+de
        if s=='parallel':H=H+diff
        if s=='relative':H=H+H.square().mean(-1,keepdim=True).sqrt()*diff
        l=m.lm_head(m.final_norm(H[:,-1]))
        torch.testing.assert_close(l,o['logits'],atol=2e-6,rtol=2e-5)
        assert not torch.equal(o['logits'],raw['logits'])
        F.cross_entropy(o['logits'],y).backward(retain_graph=True)
        assert m.refine.back.weight.grad.norm()>0
        assert m.tok_emb.weight.grad is None or m.tok_emb.weight.grad.norm()==0
        support_loss(m,o,y,'clean',.1).backward()
        assert m.tok_emb.weight.grad.norm()>0

