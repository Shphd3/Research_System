"""500M Oracle fork with a parent-conditional linear student router."""
from argparse import ArgumentParser
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from arms import ORACLE, Student
from dense_sae.checkpoint import _atomic_json_dump, load_training_checkpoint, save_training_checkpoint
from dense_sae.data import BinaryTokenDataset
from dense_sae.distributed_context import ParallelContext
from evaluate import evaluate_milestone
from moe_baseline.data_stream import DenseReferenceStream
from moe_baseline.model import DenseAlignedMoE, MoeConfig
from moe_baseline.token_policy import next_token_limit
from tree import route_deltas

EXP = Path("/data/250010109/MoE_Router/experiments")
OUT = EXP/"1130_hd4_causal_followup"
PRIOR = EXP/"1130_hd4_oracle_decay"
ORIGINAL_RUN = EXP/"1127_qwen_hd4_oracle"/"runs/formal/Qwen-HD4-Oracle"
OUT_RUN = OUT/"runs"/"handoff"
SOURCE = ORIGINAL_RUN/"milestones/token_000500000000"
CONFIG = EXP/"1125_sd_moe/standard_5090/config.json"
DEV = EXP/"20261109_atom_concentration_regularizer/data/DEV_tokens.npy"
UPDATE = 262_144
SCHEDULE = (1_000_000_000,2_000_000_000,3_000_000_000)
OBSERVE = (500_000_000,500_000_000+250_000_000//UPDATE*UPDATE,
           1_000_000_000,1_000_000_000+500_000_000//UPDATE*UPDATE,3_000_000_000)


def trial_path(margin):
    path = route_deltas(margin.detach())
    parent = torch.cat([torch.zeros_like(path[:,:1]),path[:,:-1]],1)
    offsets = parent.new_tensor((0,1,3,7))
    loc = parent+offsets
    signed = margin.gather(1,loc)*(2*(path%2)-1)
    probability = signed.sigmoid()
    return path, 1+(probability-probability.detach())


class HandoffStudent(Student):
    def install_routers(self):
        device = self.embed.weight.device
        with torch.random.fork_rng(devices=[device.index]):
            self.routers = nn.ModuleList(nn.Linear(self.config.hidden_size,15) for _ in range(4))
        self.routers.to(device)
        for layer in self.routers:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward_features(self,input_ids,attention_mask=None,segment_ids=None,load_mask=None):
        assert attention_mask is None and segment_ids is None
        h = self.embed(input_ids)
        positions = torch.arange(input_ids.size(1),device=input_ids.device)[None].expand_as(input_ids)
        valid = torch.ones_like(input_ids,dtype=torch.bool) if load_mask is None else load_mask
        for block in self.native_blocks:
            h = block(h,positions,None,valid)
        for layer,block in enumerate(self.deep_blocks):
            h = h+block.attn(block.norm1(h),positions,None)
            z = block.norm2(h)
            margin = self.routers[layer](z.flatten(0,1)).float()+block.moe.load_bias
            path,gates = trial_path(margin)
            h = h+block.moe(z,path,valid.flatten(),gates=gates)
        return None,self.norm(h)

    forward = DenseAlignedMoE.forward


def groups(model):
    return [dict(params=[p for p in model.parameters() if p.ndim>=2],weight_decay=.1),
            dict(params=[p for p in model.parameters() if p.ndim<2],weight_decay=0.)]


def add_groups(model,opt,sched):
    router_groups = groups(model.routers)
    for group in router_groups:
        group.update(lr=opt.param_groups[0]["lr"],initial_lr=sched.base_lrs[0])
        opt.add_param_group(group)
        sched.base_lrs.append(sched.base_lrs[0])
        sched.lr_lambdas.append(sched.lr_lambdas[0])
        sched._last_lr.append(sched._last_lr[0])


@torch.no_grad()
def dev_states(model,device):
    seq = 2048
    teacher = np.load(PRIOR/"teacher_DEV_probe.npz")
    x = np.load(DEV,mmap_mode="r")
    caches = [[] for _ in range(4)]
    hooks = [b.moe.register_forward_pre_hook(lambda m,args,layer=layer:
                 caches[layer].append(args[0].flatten(0,1).detach().to(torch.bfloat16).cpu()))
             for layer,b in enumerate(model.deep_blocks)]
    try:
        for serial,votes in zip(teacher["seq_ids"],teacher["votes"]):
            a = int(serial)*seq
            token = torch.as_tensor(x[a:a+seq].copy(),device=device,dtype=torch.long)[None]
            delta = torch.as_tensor(votes[:,:15],device=device)
            with torch.autocast("cuda",torch.bfloat16):
                # Explicitly call the native Oracle path during DEV collection.
                from hd4_model import HD4LM
                HD4LM.forward_features(model,token,teacher_deltas=delta)
    finally:
        for hook in hooks:
            hook.remove()
    votes = torch.from_numpy(teacher["votes"][...,:15].reshape(-1,15).copy())
    aligned = torch.from_numpy(teacher["votes"][...,15].reshape(-1).copy())>0
    teacher.close()
    return [torch.cat(x)[aligned] for x in caches],votes[aligned]


def warmup(model,rank,writer,device):
    model.eval()
    if rank==0:
        x,d = dev_states(model,device)
        model.requires_grad_(False)
        model.routers.requires_grad_(True)
        opt = torch.optim.AdamW(model.routers.parameters(),lr=.004,weight_decay=.001)
        rng = np.random.default_rng(500_017)
        offsets = torch.tensor([0,1,3,7],device=device)
        for step in range(1,201):
            sample = rng.choice(len(d),4096,replace=False)
            opt.zero_grad()
            target = d[sample].to(device)
            loss = 0.
            for i,layer in enumerate(model.routers):
                bias = model.deep_blocks[i].moe.load_bias
                path = route_deltas(target,bias)
                parent = torch.cat([torch.zeros_like(path[:,:1]),path[:,:-1]],1)
                node = parent+offsets
                teacher_logits = (target+bias).gather(1,node)
                student = (layer(x[i][sample].to(device).float())+bias).gather(1,node)
                loss = loss+F.kl_div(
                    torch.stack((F.logsigmoid(-student),F.logsigmoid(student)),dim=-1),
                    torch.stack(((-teacher_logits).sigmoid(),teacher_logits.sigmoid()),dim=-1),
                    reduction="none").sum(-1).mean()/4
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            writer.add_scalar("handoff_dev/conditional_path_kl",float(loss.detach()),step)
            if step%20==0:
                print("DEV conditional path KL",step,float(loss.detach()),flush=True)
        model.requires_grad_(True)
    for p in model.routers.parameters():
        dist.broadcast(p.detach(),src=0)
    dist.barrier()


def cutover_gate(model,rank,device,writer):
    directory = OUT_RUN/"cutover_eval"
    directory.mkdir(parents=True,exist_ok=True)
    evaluate_milestone(model,rank,device,directory,500_000_000,1908,writer)
    allow = torch.zeros((),device=device,dtype=torch.int32)
    if rank==0:
        with np.load(directory/"positions_001908.npz") as a,np.load(ORIGINAL_RUN/"positions_001908.npz") as b:
            np.testing.assert_array_equal(a["seq_ids"],b["seq_ids"])
            per_sequence = (a["loss"].reshape(1024,-1)-b["loss"].reshape(1024,-1)).mean(1)
        rng = np.random.default_rng(113023)
        replicates = rng.multinomial(1024,np.ones(1024)/1024,1000)@per_sequence/1024
        delta = float(per_sequence.mean())
        lo,hi = np.quantile(replicates,[.025,.975])
        allow.fill_(bool(delta<.01))
        _atomic_json_dump(dict(delta_nll=delta,ci_lo=float(lo),ci_hi=float(hi),threshold=.01,
                               gate_pass=bool(allow.item())),OUT_RUN/"cutover_gate.json")
    dist.broadcast(allow,src=0)
    return bool(allow.item())


def run():
    parser = ArgumentParser()
    parser.add_argument("--extend-to-3b",action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    device = torch.device("cuda",int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl",timeout=timedelta(minutes=20))
    assert dist.get_world_size()==4
    ctx = ParallelContext(rank,4)
    cfg = json.loads(CONFIG.read_text())
    model = HandoffStudent(MoeConfig.from_dict(cfg["model"]),ORACLE).to(device)
    opt = torch.optim.AdamW(groups(model),lr=.0003,betas=tuple(cfg["betas"]),eps=cfg["epsilon"],fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1.,s/1000))
    OUT_RUN.mkdir(parents=True,exist_ok=True)
    contract = hashlib.sha256((OUT/"handoff_release.sha256").read_bytes()).hexdigest()
    resume = (OUT_RUN/"latest_checkpoint.json").is_file()
    if resume:
        model.install_routers()
        add_groups(model,opt,sched)
    old_contract = json.loads((ORIGINAL_RUN/"configuration.json").read_text())["contract"]
    state = load_training_checkpoint(value=str(OUT_RUN if resume else SOURCE),
        model=model,optimizer=opt,scheduler=sched,parallel_context=ctx,
        expected_training_contract_sha256=contract if resume else old_contract)
    step,tokens,epoch,cursor = [state[k] for k in ("optimizer_step","tokens_seen","epoch","batch_in_epoch")]
    writer = SummaryWriter(str(OUT_RUN/"tensorboard")) if rank==0 else None
    if not resume:
        assert step==1908 and tokens==500_000_000
        model.install_routers()
        warmup(model,rank,writer,device)
        if not cutover_gate(model,rank,device,writer):
            if writer:
                writer.close()
            dist.destroy_process_group()
            return
        add_groups(model,opt,sched)
    dataset = BinaryTokenDataset(cfg["data_dir"],2048,max_tokens=cfg["unique_data_tokens"])
    stream = DenseReferenceStream(dataset,cfg,rank,cursor,epoch)
    model.train()
    ddp = DDP(model,device_ids=[device.index],broadcast_buffers=False,gradient_as_bucket_view=True)
    if rank==0:
        _atomic_json_dump(dict(parent=str(SOURCE),parent_contract=old_contract,contract=contract,
            initial_tokens=tokens,step=step,epoch=epoch,cursor=cursor,
            global_batch=UPDATE,training_milestones=SCHEDULE,measurement_milestones=OBSERVE,
            router="15 parent-conditional logits per deep layer; unit forward branch weights",
            shallow="native architecture, source state and normal end-to-end optimizer"),
            OUT_RUN/"configuration.json")

    def save(observe,tag):
        save_training_checkpoint(run_dir=OUT_RUN,model=model,optimizer=opt,scheduler=sched,
            parallel_context=ctx,optimizer_step=step,tokens_seen=tokens,epoch=stream.epoch,
            batch_in_epoch=stream.progress,reason=tag,keep_last_n=2,checksum=True,
            checkpoint_kind="milestone" if observe else "recovery",
            milestone_target_tokens=tokens if observe else None,
            extra_training_state={"training_contract_sha256":contract})

    def observe():
        save(True,"handoff_observation")
        evaluate_milestone(model,rank,device,OUT_RUN,tokens,step,writer)
        if rank==0:
            from handoff_monitor import measure
            measure(model,OUT_RUN,tokens,step,device)
        dist.barrier()

    if not resume:
        observe()
    stop = OBSERVE[-1] if args.extend_to_3b else OBSERVE[-2]
    while tokens<stop:
        tick = time.monotonic()
        limit = next_token_limit(tokens,3_000_000_000,SCHEDULE,UPDATE)
        batches,ids = stream.batches(4,limit)
        nt = torch.tensor(sum(int((y!=-100).sum()) for _,y in batches),device=device)
        dist.all_reduce(nt)
        assert int(nt)==limit
        model.begin_load_step()
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((),dtype=torch.float64,device=device)
        for i,(x,y) in enumerate(batches):
            with ddp.no_sync() if i<len(batches)-1 else nullcontext():
                with torch.autocast("cuda",torch.bfloat16):
                    loss = ddp(input_ids=x.to(device),target_ids=y.to(device)).lm_loss_sum
                (loss*(4/limit)).backward()
            total+=loss.detach().double()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        loads = model.end_load_step()
        dist.all_reduce(total)
        assert bool(torch.isfinite(total))
        step+=1
        tokens+=limit
        elapsed = torch.tensor(time.monotonic()-tick,device=device)
        dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
        if rank==0:
            nll = float(total/limit)
            record = dict(step=step,tokens=tokens,loss=nll,grad_norm=float(norm),
                          loads=loads,tokens_per_second=limit/float(elapsed),rank0_last_reference_sample=int(ids[-1]))
            with (OUT_RUN/"metrics.jsonl").open("a") as f:
                f.write(json.dumps(record)+"\n")
            for tag,val,at in (("tokens/train_lm_loss",nll,tokens),("updates/train_lm_loss",nll,step),
                ("tokens/train_total_loss",nll,tokens),("updates/learning_rate",sched.get_last_lr()[0],step),
                ("progress/tokens_seen",tokens,step),("progress/optimizer_step",step,tokens),
                ("progress/effective_tokens_per_update",limit,step)):
                writer.add_scalar(tag,val,at)
            print("HD4-Handoff-500M",step,tokens,nll,record["tokens_per_second"],flush=True)
        if tokens in OBSERVE:
            observe()
        elif step%250==0:
            save(False,"resume")
    assert tokens==stop
    if rank==0:
        _atomic_json_dump(dict(tokens=tokens,step=step),OUT_RUN/f"completed_{tokens}.json")
        writer.close()
    dist.destroy_process_group()


if __name__=="__main__":
    run()
