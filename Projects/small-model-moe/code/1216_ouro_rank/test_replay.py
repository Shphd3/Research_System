"""Check exact replay with a random small-width native 24-layer 4-pass model."""
from replay import *
@torch.inference_mode()
def test():
    torch.manual_seed(1216)
    cfg=OuroConfig.from_pretrained(str(MODEL))
    cfg.num_attention_heads=cfg.num_key_value_heads=2
    cfg.head_dim=32
    cfg.hidden_size=64
    cfg.vocab_size=97
    cfg.intermediate_size=128
    cfg._attn_implementation='sdpa'
    net=OuroForCausalLM(cfg).eval().bfloat16().cuda()
    X=torch.randint(1,95,(3,33),device='cuda')
    baseline,cache,kv=native(net,X,observe=True)
    assert len(kv)==192
    r=Suffix(net,cache)
    edit=lambda j,b: (b,torch.zeros_like(r.orig[j,b]))
    r.verify(X,cache,baseline,{'single':{59:edit(11,'K')},
              'whole':{n:edit(n%24,'V') for n in range(48,72)}})
    assert torch.equal(baseline,native(net,X)[0])
if __name__=='__main__':test()
