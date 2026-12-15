"""Run the uploaded split attention on the frozen architecture and data contract of A0."""
import contextlib
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint

from model import Qwen3Attention, Qwen3Config, Qwen3LM, _rope
from rankone import ExtractionScheduler, GeometryAdamW, rankone_modules
from train import configure_rankone_layers, prepare_rank_shapes, setup

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def write(path, value):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    os.replace(tmp, path)

def emit(path, event):
    with path.open("a") as f:
        f.write(json.dumps(event,allow_nan=False)+"\n")
    if event.get("event") in {"train", "validation", "start", "first_step_gradients"}:
        print(json.dumps(event, allow_nan=False), flush=True)

def import_native(cfg):
    source = Path(cfg["a0_reference"]["source_dir"])
    sys.path[:0] = [str(source/"vendor"), str(source)]
    from moe_baseline.model import DenseAlignedMoE
    from dense_sae.data import BinaryTokenDataset
    from moe_baseline.data_stream import DenseReferenceStream, global_fingerprint
    from moe_baseline.token_policy import next_token_limit
    return DenseAlignedMoE, BinaryTokenDataset, DenseReferenceStream, global_fingerprint, next_token_limit

class ReplayLoadCounts:
    """A checkpoint may be replayed for both the auxiliary and total derivatives."""
    def __init__(self, moe):
        self.moe = moe
    def __enter__(self):
        self.previous = self.moe._recomputing
        self.moe._recomputing = True
    def __exit__(self, *exc):
        self.moe._recomputing = self.previous

class SplitA0(nn.Module):
    """Keep the saved A0 embedding, eight FFNs, norms and non-target attention."""
    def __init__(self, native, cfg):
        super().__init__()
        self.embed, self.norm, self.layers = native.embed, native.norm, native.blocks
        self.config, self.ce_fn = native.config, type(native)._ce
        self.options = Qwen3Config(**cfg["model"])
        self.eval_step = 0
        self.recompute_layers = set(cfg["training"]["recompute_split_layers"])
        targets = set(self.options.split_attention["target_layers"])
        for i in sorted(targets):
            b = self.layers[i]
            attn = Qwen3Attention(self.options)
            attn.configure(i, None, targets, targets)
            for dst, src in (("q_proj","q"),("k_proj","k"),("v_proj","v"),("o_proj","o"),
                             ("q_norm","qnorm"),("k_norm","knorm")):
                setattr(attn, dst, getattr(b.attn,src))
            del b.attn
            b.self_attn = attn
        self.target_names = configure_rankone_layers(self,cfg)
        if len(self.target_names) != 4*len(targets):
            raise ValueError("A0 requires four rank-one projections per selected layer")

    @property
    def output_weight(self):
        return self.embed.weight

    @property
    def blocks(self):
        return self.layers

    def forward_features(self, ids):
        hidden, *_ = self.features(ids,torch.ones_like(ids,dtype=torch.bool),self.eval_step,False,False)
        return hidden,self.norm(hidden)

    def block(self, block, x, ids, valid, positions, rotary, step, observe):
        a = block.norm1(x)
        if hasattr(block,"self_attn"):
            ctx = Qwen3LM._context(ids,step,None,True,observe)
            z = block.self_attn(a,*rotary,ctx)
            bal, ortho = ctx["balance"][0], ctx["orthogonality"][0]
            traces = ctx["layers"]
        else:
            z = block.attn(a,positions,None)
            bal = ortho = x.new_zeros(())
            traces = {}
        hidden = x + z
        return hidden + block.moe(block.norm2(hidden),valid), bal, ortho, traces

    def features(self, ids, valid, step, observe, checkpoint_blocks):
        x = self.embed(ids)
        pos = torch.arange(ids.shape[1],device=ids.device).expand_as(ids)
        dtype = torch.get_autocast_gpu_dtype() if ids.is_cuda and torch.is_autocast_enabled() else x.dtype
        rot = _rope(ids.shape[1],self.options.head_dim,self.options.rope_theta,ids.device,dtype)
        balances, penalties, traces = [], [], {}
        for index,b in enumerate(self.layers):
            if self.training and (checkpoint_blocks or index in self.recompute_layers):
                def run(x, block=b):
                    return self.block(block,x,ids,valid,pos,rot,step,observe)
                def contexts(block=b):
                    return contextlib.nullcontext(),ReplayLoadCounts(block.moe)
                x, bal, orth, trace = checkpoint(run,x,use_reentrant=False,context_fn=contexts)
            else:
                x, bal, orth, trace = self.block(b,x,ids,valid,pos,rot,step,observe)
            if hasattr(b,"self_attn"):
                balances.append(bal);penalties.append(orth);traces.update(trace)
        return x,torch.stack(balances).mean(),torch.stack(penalties).mean(),traces

    def forward(self, ids, targets, step=0, observe=False, checkpoint_blocks=False):
        valid = targets.ne(-100)
        x,bal,ortho,traces = self.features(ids,valid,step,observe,checkpoint_blocks)
        ce,count = self.ce_fn(self,self.norm(x),targets,valid)
        return ce,count,bal,ortho,traces

class GeometryParameters:
    """Restrict the attachment's geometry optimizer to its 16 dynamic matrices."""
    def __init__(self, model):
        self.model = model
    def named_parameters(self):
        for prefix, module in rankone_modules(self.model):
            for name, tensor in module.named_parameters(recurse=False):
                yield prefix+"."+name,tensor
    def parameters(self):
        return (p for _,p in self.named_parameters())
    def named_modules(self):
        return self.model.named_modules()
    def get_submodule(self,name):
        return self.model.get_submodule(name)

def optimizers(model,cfg):
    view = GeometryParameters(model)
    dynamic = {id(p) for _,p in view.named_parameters()}
    ordinary = [p for p in model.parameters() if id(p) not in dynamic]
    opts=cfg["optimizer"]
    betas = (opts["beta1"],opts["beta2"])
    groups=[dict(params=[p for p in ordinary if p.ndim>=2],weight_decay=opts["weight_decay"]),
            dict(params=[p for p in ordinary if p.ndim<2],weight_decay=0.)]
    regular = torch.optim.AdamW(groups,lr=opts["lr"],betas=betas,eps=opts["eps"],fused=True)
    geometry = GeometryAdamW(view,lr=opts["lr"],betas=betas,eps=opts["eps"],
                             weight_decay=opts["weight_decay"], step_mode="grouped")
    return regular,geometry

def audited_parameters(model):
    parts = {"q_leaves":{},"o_leaves":{},"router":{},"gamma":{}}
    for b in model.layers:
        if hasattr(b,"self_attn"):
            a = b.self_attn
            for group in ("q_leaves","o_leaves","router"):
                parts[group].update({f"{a.layer_id}.{n}":p for n,p in getattr(a.experts,group).named_parameters()})
            parts["gamma"][str(a.layer_id)]=a.gamma
    return parts

def norm(values):
    return float(torch.stack([x.detach().float().norm().square() for x in values]).sum().sqrt())

def wrap(model,device,world):
    if world==1:
        return model
    return DDP(model,device_ids=[device.index],broadcast_buffers=False,gradient_as_bucket_view=True,
               find_unused_parameters=True)

def snapshot(path,model,regular,geo,scheduler,cfg,identity,step,tokens,streams,rank,world):
    local=dict(rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
               numpy=np.random.get_state(),python=random.getstate(),lanes={s.rank:s.state() for s in streams})
    states=[None]*world if world>1 else [local]
    if world>1:
        dist.all_gather_object(states,local)
    if rank==0:
        tmp=path.with_suffix(".tmp")
        torch.save(dict(step=step,tokens=tokens,config_digest=identity,model=model.state_dict(),optimizer=regular.state_dict(),
            geometry=geo.state_dict(),scheduler=scheduler.state_dict(),ranks={n:m.rank for n,m in rankone_modules(model)},
            workers=states,lr_next=cfg["optimizer"]["lr"]*min(1.,step/cfg["optimizer"]["warmup_steps"])),tmp)
        os.replace(tmp,path)
        receipt=dict(step=step,tokens=tokens,path=str(path),sha256=sha(path))
        write(path.with_suffix(".json"),receipt)
        write(path.parent/"latest_checkpoint.json",receipt)
    if world>1: dist.barrier()

@torch.no_grad()
def evaluate(model,dataset,lanes,cfg,device,world,step):
    model.eval()
    n=cfg["evaluation"]["initial_validation_sequences"]//4
    micro=cfg["evaluation"]["micro_batch_size"]
    sums=torch.zeros(2,device=device,dtype=torch.float64)
    for lane in lanes:
        for start in range(lane*n,(lane+1)*n,micro):
            batch=[dataset[j] for j in range(start,start+micro)]
            x,y=(torch.stack(items).to(device) for items in zip(*batch))
            with torch.autocast("cuda",torch.bfloat16):
                loss,count,*_=model(x,y,step)
            sums[0]+=loss.detach();sums[1]+=count
    if world>1: dist.all_reduce(sums)
    model.train()
    return {"validation_nll":float(sums[0]/sums[1]),"valid_targets":int(sums[1])}

def run(cfg,args):
    native_cls,data_cls,stream_cls,fingerprint,limit_at=import_native(cfg)
    rank,world,local,device=setup("cuda")
    precheck=bool(args.stop_after_step and args.stop_after_step<=5)
    sequential=world==1 and precheck and os.environ.get("A0_PRECHECK_SERIAL_LANES")=="1"
    if world!=cfg["distributed"]["world_size"] and not sequential:
        raise RuntimeError(f"physical world size {world} does not match A0")
    if world>1:
        devices=[None]*world
        dist.all_gather_object(devices,torch.cuda.get_device_name(device))
        if any("H100" not in d or "MIG" in d for d in devices):
            raise ValueError(f"expected four full H100 devices, saw {devices}")
    out=Path(args.out_dir or cfg["run"]["out_dir"]).resolve()
    log=out/"history.jsonl"
    if rank==0:
        out.mkdir(parents=True,exist_ok=True)
        if not args.resume and any(out.iterdir()): raise FileExistsError(out)
    if world>1: dist.barrier()
    a0=cfg["a0_reference"];base=a0["native_contract"]; source=Path(a0["source_dir"])
    identity=sha(Path(args.config).resolve())
    if sha(a0["resolved_config"])!=a0["resolved_sha256"] or sha(cfg["data"]["manifest"])!=base["data_manifest_sha256"]:
        raise ValueError("A0 configuration or data manifest hash changed")
    initial=Path(a0["initial_identity"]["path"])
    if rank==0 and sha(initial)!=a0["initial_identity"]["sha256"]: raise ValueError("initial state hash mismatch")
    if world>1: dist.barrier()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    seed=cfg["run"]["seed"];torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    native=native_cls(base["model"])
    ck=torch.load(initial,map_location="cpu",mmap=True)
    assert ck["model_config"]==base["model"] and ck["seed"]==seed
    native.load_state_dict(ck["model"],strict=True)
    del ck
    model=SplitA0(native,cfg).to(device)
    del native
    start=tokens=0; restored=None
    if args.resume:
        restored=torch.load(args.resume,map_location="cpu",mmap=True)
        if restored["config_digest"]!=identity: raise ValueError("resume config digest mismatch")
        prepare_rank_shapes(model,restored["ranks"])
        model.load_state_dict(restored["model"],strict=True)
        start,tokens=restored["step"],restored["tokens"]
    model.train();regular,geometry=optimizers(model,cfg)
    scheduler=ExtractionScheduler(cfg["rankone"],model)
    lanes=list(range(4)) if sequential else [rank]
    dataset=data_cls(base["data_dir"],base["seq_len"],max_tokens=base["unique_data_tokens"])
    valset=data_cls(base["validation_dir"],base["seq_len"])
    streams=[]
    for lane in lanes:
        state=restored["workers"][rank]["lanes"][lane] if restored else {}
        stream=stream_cls(dataset,base,lane,state.get("updates_in_epoch",0),state.get("epoch",0))
        if restored and stream.state()!=state: raise RuntimeError("sampler restoration mismatch")
        streams.append(stream)
    if restored:
        regular.load_state_dict(restored["optimizer"]);geometry.load_state_dict(restored["geometry"])
        scheduler.load_state_dict(restored["scheduler"])
        saved=restored["workers"][rank];torch.set_rng_state(saved["rng"]);torch.cuda.set_rng_state(saved["cuda"])
        np.random.set_state(saved["numpy"]);random.setstate(saved["python"]);del restored
    ddp=wrap(model,device,world)
    hist=json.loads((source/"audit/dense10b_expected_fingerprints.json").read_text())
    proto=cfg["training"]; exp=cfg["model"]["hier_qo_experts"];amp=lambda:torch.autocast("cuda",torch.bfloat16)
    cap=base["global_valid_tokens_per_update"];milestones=set(base["milestone_tokens"])
    micro=proto["micro_batch_size"];last=min(args.stop_after_step or proto["max_steps"],proto["max_steps"])
    if rank==0:
        info=dict(event="start",at_utc=time.time(),physical_world=world,rank0_device=torch.cuda.get_device_name(device),
                  serial_reference_lanes=sequential,real_microbatch=micro,sequence_length=base["seq_len"],
                  config_sha256=identity,initial_sha256=a0["initial_identity"]["sha256"],data_sha256=base["data_manifest_sha256"],
                  split_parameters=model.target_names,target_tokens=base["target_tokens"],start_step=start)
        write(out/"run_status.json",dict(status="RUNNING",**info));write(out/"resolved_config.json",cfg);emit(log,info)
    if not start:
        vals=evaluate(model,valset,lanes,cfg,device,world,0)
        if rank==0: emit(log,dict(event="validation",step=0,**vals))
        if not precheck: snapshot(out/"initial_00000000.pt",model,regular,geometry,scheduler,cfg,identity,0,0,streams,rank,world)
    eval_cache = None
    for idx in range(start,last):
        step=idx+1;torch.cuda.synchronize(device);tic=time.monotonic()
        limit=limit_at(tokens,base["target_tokens"],milestones,cap)
        batches=[];ids=[];masks=[]
        for stream in streams:
            bs,seq_ids=stream.batches(micro,limit);batches.extend(bs);ids.extend(seq_ids)
            masks.extend(y.ne(-100).numpy() for _,y in bs)
        if idx<len(hist):
            piece=(ids,np.concatenate(masks))
            gathered=[piece] if world==1 else [None]*world
            if world>1:dist.all_gather_object(gathered,piece)
            sig,_,_,valid_total=fingerprint([i for it,_ in gathered for i in it],np.concatenate([m for _,m in gathered]))
            if [sig,valid_total,tokens+limit]!=hist[idx]: raise ValueError(f"data identity mismatch at {step}")
        else:sig=None
        rate=cfg["optimizer"]["lr"]*min(1.,idx/cfg["optimizer"]["warmup_steps"])
        for group in regular.param_groups:group["lr"]=rate
        geometry.defaults["lr"]=rate;model.zero_grad(set_to_none=True)
        for b in model.layers:b.moe.begin_load_step()
        stats=torch.zeros(4,dtype=torch.float64,device=device)
        groups=audited_parameters(model) if idx==0 else {}
        named=[(g,n,p) for g,d in groups.items() for n,p in d.items()]
        aux_sums=[torch.zeros_like(p) for _,_,p in named] if precheck and idx==0 else []
        traces=None
        for k,(x,y) in enumerate(batches):
            sync=ddp.no_sync() if world>1 and k+1<len(batches) else contextlib.nullcontext()
            with sync:
                x=x.to(device);y=y.to(device)
                sample=bool(cfg["spectral_monitor"]["enabled"] and step%cfg["spectral_monitor"]["interval"]==0 and k+1==len(batches) and rank==0)
                with amp():
                    ce,count,bal,orth,t=ddp(x,y,idx,sample,base["model"]["gradient_checkpointing"])
                    aux=(bal*exp["load_balance_weight"]+orth*exp["ortho_loss_weight"])*count*(world/limit)
                    loss=ce*(world/limit)+aux
                if aux_sums:
                    grads=torch.autograd.grad(aux,[p for _,_,p in named],allow_unused=True,retain_graph=True)
                    for v,g in zip(aux_sums,grads):
                        if g is not None:v.add_(g.detach())
                    del grads
                loss.backward()
            stats[0]+=ce.detach();stats[1]+=count;stats[2]+=bal.detach()*count;stats[3]+=orth.detach()*count
            if sample:traces=t
        if world>1:dist.all_reduce(stats)
        if int(stats[1])!=limit:raise ValueError("count of supervised tokens disagrees with baseline")
        if named:
            bygroup={g:{} for g in groups}
            for g in groups:
                indices=[j for j,(group,n,p) in enumerate(named) if group==g]
                total_grads=[named[j][2].grad.detach() if named[j][2].grad is not None else torch.zeros_like(named[j][2]) for j in indices]
                bygroup[g]["total"]=norm(total_grads)
                if aux_sums:
                    aux_grads=[aux_sums[j] for j in indices]
                    bygroup[g].update(auxiliary=norm(aux_grads),language=norm([a-b for a,b in zip(total_grads,aux_grads)]))
            if rank==0:emit(log,dict(event="first_step_gradients",step=step,global_batch_valid=limit,groups=bygroup))
            if any(not math.isfinite(bygroup[g]["total"]) or bygroup[g]["total"]<=0 for g in ("q_leaves","o_leaves","router")):
                raise FloatingPointError("nonpositive or nonfinite step-one gradient")
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["optimizer"]["grad_clip"],error_if_nonfinite=True))
        if not bool(stats.isfinite().all()):raise FloatingPointError("Nonfinite training statistics")
        regular.step();geometry.step()
        for b in model.layers:
            load=b.moe.end_load_step(base["model"]["load_bias_update_rate"])
            if int(load["valid_tokens"])!=limit:raise ValueError("incorrect FFN load-bias target count")
        change=scheduler.run(model,step,cfg["rankone"]["threshold_tolerance"])
        if change.changed:
            geometry.on_extraction(change.replacements)
            if world>1:
                del ddp
                dist.barrier()
                ddp=wrap(model,device,world)
        tokens+=limit
        torch.cuda.synchronize(device)
        readings=torch.tensor([time.monotonic()-tic,torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=device,dtype=torch.float64)
        if world>1:dist.all_reduce(readings,op=dist.ReduceOp.MAX)
        if rank==0:
            row=dict(event="train",step=step,training_tokens_seen=tokens,valid_targets=limit,train_nll=float(stats[0]/limit),
                 grad_norm=grad,learning_rate=rate,tokens_per_second=limit/float(readings[0]),peak_allocated_gib=float(readings[1])/2**30,
                 peak_reserved_gib=float(readings[2])/2**30,device_total_gib=torch.cuda.get_device_properties(device).total_memory/2**30,
                 load_balance=float(stats[2]/limit),orthogonality=float(stats[3]/limit),batch_mask_sha256=sig)
            if step%cfg["run"]["log_every"]==0 or step<=20:emit(log,row)
            write(out/"run_status.json",dict(status="RUNNING",**row))
            for event in change.events+change.checks:emit(log,dict(event,training_tokens_seen=tokens))
            if traces is not None:emit(log,dict(event="spectral_monitor",step=step,training_tokens_seen=tokens,layers=traces))
        stage_boundary=step==cfg["evaluation"]["at_reference_stage_step"]
        if step%cfg["run"]["eval_every"]==0 or tokens in milestones or stage_boundary:
            from evaluation import EvalData,evaluate_features
            from routing import set_scores
            model.eval_step=step
            if eval_cache is None:eval_cache=EvalData(device)
            eval_cfg=dict(base,arm=cfg["run"]["setting"],evaluation_root=str(out/"eval"))
            vals=evaluate_features(model,eval_cfg,rank,device,step,tokens,eval_cache)
            set_scores(model,None)
            if rank==0:emit(log,dict(event="validation",step=step,training_tokens_seen=tokens,validation_nll=vals["lm_loss"],**vals))
        is_milestone=tokens in milestones or stage_boundary
        if is_milestone or step%cfg["run"]["checkpoint_every"]==0:
            name=("milestone_" if is_milestone else "checkpoint_")+f"{step:08d}.pt"
            snapshot(out/name,model,regular,geometry,scheduler,cfg,identity,step,tokens,streams,rank,world)
            if rank==0:
                for old in sorted(out.glob("checkpoint_*.pt"))[:-cfg["run"]["keep_last_checkpoints"]]:
                    old.unlink();old.with_suffix(".json").unlink(missing_ok=True)
    if rank==0:
        write(out/"run_status.json",dict(status="PRECHECK_COMPLETE" if precheck else "COMPLETE",step=last,
             training_tokens_seen=tokens,physical_world=world,serial_reference_lanes=sequential))
    if world>1: dist.destroy_process_group()
