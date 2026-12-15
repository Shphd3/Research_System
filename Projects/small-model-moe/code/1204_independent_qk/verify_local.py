"""One-batch functional gates for the exact production attention class."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from a0_formal import import_native, SplitA0
from independent_qk import IndependentAttention
from model import _rope
from rankone import rankone_modules

torch.manual_seed(17)
cfg=json.loads(Path("config.json").read_text())
native,*_=import_native(cfg)
original=copy.deepcopy(cfg["a0_reference"]["native_contract"]["model"])
with torch.device("meta"):
    full=SplitA0(native(original),cfg)
    total=sum(p.numel() for p in full.parameters())
    active=total-sum(p.numel() for n,p in full.named_parameters() if ".moe.experts." in n)*6//8
    active-=sum(p.numel() for n,p in full.named_parameters() if "_side.experts." in n)*3//4
original.update(hidden_size=32,intermediate_size=48,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                vocab_size=127,max_position_embeddings=16,ce_chunk_tokens=16)
cfg["model"].update(hidden_size=32,intermediate_size=48,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                    vocab_size=127,max_seq_len=16)
old=native(original)
reference=copy.deepcopy(old.blocks[0].attn)
model=SplitA0(old,cfg)
attn=model.layers[0].self_attn
x=torch.randn(2,13,32)
pos=torch.arange(x.size(1)).expand(x.size(0),-1)
rot=_rope(13,8,original["rope_theta"],x.device,torch.float32)
y, routes=attn(x,*rot,collect=True)
assert routes[0].shape==routes[1].shape==(2,13) and (routes[0]!=routes[1]).any()
changed=x.clone()
changed[:,8:]=torch.randn_like(changed[:,8:])
other,_=attn(changed,*rot)
torch.testing.assert_close(y[:,:8],other[:,:8],rtol=1e-5,atol=1e-6)
duplicate,_=attn(x,*rot,duplicate_shared=True)
torch.testing.assert_close(duplicate,reference(x,pos,None),rtol=1e-5,atol=1e-6)
# Track expert input and maps while changing one shared query projection row.
def images():
    maps=[]
    saved=attn.attention
    def store(q,k,v):
        s=q@k.repeat_interleave(2,1).transpose(-1,-2)/8**.5
        a=s.masked_fill(torch.ones(13,13,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)
        torch.testing.assert_close(a.sum(-1),torch.ones_like(a[...,0]))
        maps.append(a.detach())
        return saved(q,k,v)
    attn.attention=store
    try: attn(x,*rot)
    finally: attn.attention=saved
    return maps
saved=attn.q_side.route
gate,ids=saved(attn.q_proj(x))
def fixed(signal):
    return gate,ids
attn.q_side.route=fixed
before=images()
with torch.no_grad():attn.q_proj.residual[0].add_(1.)
after=images()
assert not torch.allclose(before[0],after[0])
torch.testing.assert_close(before[1],after[1],rtol=0,atol=0)
attn.q_side.route=saved
for side in (attn.q_side,attn.k_side):
    inputs=[]
    hooks=[expert.register_forward_pre_hook(lambda mod,args,index=i:inputs.append((index,args[0].detach())))
           for i,expert in enumerate(side.experts)]
    proj=attn.q_proj if side is attn.q_side else attn.k_proj
    _,_,chosen=side(x,proj(x))
    for i,received in inputs:
        torch.testing.assert_close(received,x[chosen==i])
    for hook in hooks:hook.remove()
ids=torch.randint(127,(2,13))
ce,n,*_=model(ids,ids.roll(-1,1))
(ce/n).backward()
norms={}
for name,p in model.named_parameters():
    if "_side.encoder." in name:
        assert p.grad.isfinite().all() and p.grad.norm()>0
        norms[name]=float(p.grad.norm())
for side, selected in zip((attn.q_side,attn.k_side),attn(x,*rot,collect=True)[1]):
    # Independently isolate a one-expert route to audit exact zero inactive gradients.
    side.zero_grad(set_to_none=True)
    route=side.route
    side.route=lambda signal: (signal[...,0].sigmoid(),torch.zeros(signal.shape[:2],dtype=torch.long))
    proj=attn.q_proj if side is attn.q_side else attn.k_proj
    side(x,proj(x))[0].square().mean().backward()
    assert side.experts[0].weight.grad.norm()>0
    assert all(torch.count_nonzero(e.weight.grad)==0 for e in side.experts[1:])
    side.route=route
for _, projection in rankone_modules(model):
    w=projection.effective_weight().detach().clone()
    u,s,v=torch.linalg.svd(w,full_matrices=False)
    projection.append(u[:,0],v[0],s[0])
    torch.testing.assert_close(projection.effective_weight(),w,rtol=2e-5,atol=1e-7)
print(json.dumps(dict(status="PASS", parameters=total, active_per_token=active, router_gradients=norms,
    cases=["causal_prefix","independent_routes","full_expert_input","two_normalized_maps",
           "isolated_shared_perturbation","A0_duplicate_map_initialization","pure_CE_router_backward",
           "zero_unselected_gradient","rankone_shared_weight_continuity"])))
