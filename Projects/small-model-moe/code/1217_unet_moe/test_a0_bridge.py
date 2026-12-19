import pytest,torch
import sys
from pathlib import Path
from universal import ROOT
source=ROOT.parent/'20261031_dense_order_aligned_moe_baseline'
if (Path(__file__).resolve().parent/'native').is_dir():
    source=Path(__file__).resolve().parent/'native'
sys.path.extend([str(source),str(source/'vendor')])
from a0_bridge import LayerRead,budget
from moe_baseline.model import MoeConfig,DenseAlignedMoE
def tiny(seed=7,variant='paired',recompute=False):
    torch.manual_seed(seed)
    c=MoeConfig(hidden_size=32,num_attention_heads=8,num_key_value_heads=4,head_dim=8,
                vocab_size=129,intermediate_size=36,num_experts=4,num_hidden_layers=4,
                max_position_embeddings=64,ce_chunk_tokens=16,gradient_checkpointing=recompute)
    return LayerRead(c,variant,8)
def test_standard():
    x=tiny(variant='standard')
    y=DenseAlignedMoE(x.config)
    y.load_state_dict(x.state_dict())
    inp=torch.randint(0,129,(2,14))
    for e in (x,y):
        e.eval()
    assert torch.equal(x(inp,return_logits=True).logits,y(inp,return_logits=True).logits)
    assert x.parameter_counts()==tiny().parameter_counts()
@pytest.mark.parametrize('mode',['standard','paired','deep','local','shallow_v','global','all_rotary'])
def test_paths(mode):
    a=tiny(variant=mode)
    b=tiny(variant=mode,recompute=True)
    b.load_state_dict(a.state_dict())
    u=torch.randint(0,129,(2,14));v=u.clone();v[:,7:]=(u[:,7:]+5)%129
    y=torch.randint(0,129,(2,14));y[:,8:]=-100
    d={}
    for m in (a,b):
        m.eval()
        z=m(u,return_logits=True)
        alt=m(v,return_logits=True)
        assert torch.equal(z.logits[:,:7],alt.logits[:,:7])
        m.train();m.begin_load_step()
        loss=m(u,target_ids=y)
        assert int(loss.lm_tokens)==16
        loss.lm_loss_sum.backward()
        cnt=m.end_load_step()
        assert all(l['assignments']==32 and l['bias_updates']==1 for l in cnt.values())
        for k,p in m.named_parameters():
            assert p.grad is not None
            torch.testing.assert_close(d.setdefault(k,p.grad),p.grad,rtol=0.,atol=0.)
        assert (m.blocks[-1].attn.q.weight.grad.reshape(8,4,2,32).abs().sum((0,2,3))>0).all()
def test_activity():
    c=MoeConfig()
    for m in ('paired','standard'):
        r=budget(c,m)
        assert r['active_parameters']==507988992-301989888*3//4
    assert budget(c,'standard')['linear']==budget(c,'paired')['linear']
    assert budget(c,'standard')['selected']>budget(c,'paired')['selected']

