"""Validate the formal hybrid model's DDP reduction against four serial batches."""
import copy
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from a0_formal import SplitA0, import_native, write

cfg = json.loads((Path(__file__).parent/"configs/a0_8l_mid_split_hier_qo_submit.json").read_text())
native, *_ = import_native(cfg)
s = cfg["a0_reference"]["native_contract"]["model"]
s.update(vocab_size=83,hidden_size=32,intermediate_size=40,head_dim=8,num_attention_heads=4,
         num_key_value_heads=2,max_position_embeddings=16,ce_chunk_tokens=8)
cfg["model"].update(vocab_size=83,hidden_size=32,intermediate_size=40,head_dim=8,num_attention_heads=4,
         num_key_value_heads=2,max_seq_len=16)
torch.set_num_threads(1);torch.manual_seed(17)
dist.init_process_group("gloo");rank=dist.get_rank();w=dist.get_world_size()
assert w==4
m=SplitA0(native(s),cfg)
ddp=DistributedDataParallel(m,find_unused_parameters=True,broadcast_buffers=False,gradient_as_bucket_view=True)
ref=copy.deepcopy(m)
def batch(lane):
    gen=torch.Generator().manual_seed(17+lane)
    x=torch.randint(0,83,(2,12),generator=gen)
    return x[:,:-1],x[:,1:]
def loss(net,x,y,step):
    a,n,b,c,_=net(x,y,step)
    return a/n+b*.01+c*.0001
evidence=[]
for idx in [0,1,1000]:
    ddp.zero_grad(set_to_none=True);ref.zero_grad(set_to_none=True)
    loss(ddp,*batch(rank),idx).backward()
    for i in range(w):
        (loss(ref,*batch(i),idx)/w).backward()
    high=0.; max_scale=0.; relative=0.
    for (n,p),(n2,q) in zip(m.named_parameters(),ref.named_parameters()):
        assert n==n2
        if p.numel() and (p.grad is not None or q.grad is not None):
            v=p.grad if p.grad is not None else torch.zeros_like(p)
            t=q.grad if q.grad is not None else torch.zeros_like(q)
            high=max(high,float((v-t).abs().max()))
            max_scale=max(max_scale,float(t.abs().max()))
            error=float((v-t).norm()) / max(float(t.norm()),1e-7)
            relative=max(relative,error)
            if not torch.allclose(v,t,rtol=1e-5,atol=2e-6):
                raise AssertionError((idx,n,high,error,float(t.abs().max())))
        if p.grad is not None:
            with torch.no_grad():
                p.add_(p.grad,alpha=-.0003);q.copy_(p)
    evidence.append({"step_input":idx,"max_gradient_absolute_difference":high,
                     "maximum_reference_gradient":max_scale,"max_parameter_relative_l2":relative})
if rank==0:
    write(Path(os.environ["A0_DDP_RECEIPT"]),dict(status="PASS",backend="gloo",physical_world=4,
          config="eight layers, reduced width/vocabulary, exact formal modules",rows=evidence))
dist.destroy_process_group()
