"""CPU Gloo four-rank replay against unwrapped one-rank gradient accumulation on identical examples."""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.nn import functional as F
import train_e04 as t


def run(a):
    rank=int(t.os.environ.get("RANK",0));world=int(t.os.environ.get("WORLD_SIZE",1))
    assert world==4
    torch.set_num_threads(1)
    t.dist.init_process_group("gloo")
    device=torch.device("cpu")
    model=t.LookupModel.from_checkpoint(t.DATA.parent/"results/qwen/course_17/adapter.pt",device).eval()
    train=t.load_panel("train")
    wiki=np.load(t.ROOT/"data/language_train.npy",mmap_mode="r")
    def batch(rank):
        sel=np.asarray([5+rank]);w=np.asarray([20+rank])
        pos=np.asarray([63+rank])
        row=t.take(train,sel)
        inp,p,y,_=t.supervised_batch(row,wiki[w],pos,device)
        assert p[0,0].item()==int(row["lengths"][0])-1
        assert p[1,0].item()==pos.item()
        assert np.array_equal(inp[0,:p[0,0]+1].numpy(),row["input_ids"][0,:row["lengths"][0]])
        assert np.array_equal(inp[1,:p[1,0]+1].numpy(),wiki[w[0],:pos[0]+1])
        assert y[1].item()==wiki[w[0],pos[0]+1]
        cache=t.prepare_cache(model,inp,p)
        return cache,t.baseline(model,cache),y
    def calc(wrapper, example):
        cache,base,target=example
        hidden=wrapper(model,cache,base,torch.zeros_like(cache.positions))[:,0]
        assert torch.equal(hidden,cache.native[:,0].float())
        return t.checked_loss_parts(F.linear(hidden.float(),model.fp32_head),target,1)
    wrapper=t.TrainableReadout(t.Expert("shared",17))
    ddp=DistributedDataParallel(wrapper,broadcast_buffers=False)
    ex=batch(rank)
    entity,wik=calc(ddp,ex);loss=entity+.5*wik;loss.backward()
    ordered=lambda w:torch.cat([p.grad.flatten() for p in w.parameters()])
    grads=ordered(wrapper).clone();peak=(grads-grads.clone()).abs().max()
    broadcast=grads.clone();t.dist.broadcast(broadcast,0)
    assert torch.equal(grads,broadcast)
    if rank==0:
        reference=t.TrainableReadout(t.Expert("shared",17))
        diagnostics=t.TrainableReadout(t.Expert("shared",17))
        norms=[]
        for i in range(2):
            diagnostics.zero_grad(set_to_none=True)
            parts=calc(diagnostics,ex)
            parts[i].backward()
            norms.append(float(ordered(diagnostics).norm()))
        assert min(norms)>0 and np.isfinite(norms).all()
        losses=[]
        for i in range(world):
            e,w=calc(reference,ex if i==0 else batch(i));losses.append(float(e+.5*w))
            ((e+.5*w)/world).backward()
        ref_grad=ordered(reference)
        err=float((grads-ref_grad).abs().max());rel=float((grads-ref_grad).norm()/ref_grad.norm())
        assert torch.allclose(grads,ref_grad,atol=2e-6,rtol=1e-4),(err,rel)
        for m in (wrapper,reference):
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=0.).step()
        weights=lambda w:torch.cat([p.detach().flatten() for p in w.parameters()])
        update_diff=float((weights(wrapper)-weights(reference)).abs().max())
        assert update_diff<5e-6,update_diff
        t.write_json(a.output,dict(world_size=world,backend="Gloo",device="CPU",zero_initial_native_exact=True,
                    visible_inputs_match_prefix=True,entity_ce_grad_norm=norms[0],wiki_ce_grad_norm=norms[1],
                    rank_replica_gradients_bitwise_equal=True,global_objective=float(np.mean(losses)),
                    distributed_vs_serial_grad_max_abs=err,distributed_vs_serial_grad_norm_relative=rel,
                    distributed_vs_serial_adamw_max_abs=update_diff,passed=True))
    t.dist.barrier();t.dist.destroy_process_group()


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True)
    run(ap.parse_args())
