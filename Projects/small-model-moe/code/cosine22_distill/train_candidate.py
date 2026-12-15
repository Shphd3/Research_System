"""A0 counted DDP loop adapted for the narrow-residual candidate.

Data ordering, optimizer, checkpoint and small-validation semantics are inherited
from the 20261031 Dense-order-aligned A0 implementation.
"""
import os
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')
import sys
sys.path.insert(0, "/data/250010109/dependency_packages/hf_transformers_qwen3")
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import socket
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from dense_sae.data import BinaryTokenDataset
from dense_sae.data_contract import verify_frozen_training_view, verify_frozen_validation_view
from dense_sae.tokenizer_contract import fingerprint_tokenizer
from dense_sae.distributed_context import ParallelContext
from dense_sae.checkpoint import (save_training_checkpoint, load_training_checkpoint,
    capture_rng_state, _atomic_json_dump, _atomic_torch_save, PreemptionMonitor)
from model import MoeConfig, Student, Teacher
from heldout import evaluate_heldout, verify_heldout
from moe_baseline.train import digest, json_digest, append, seed_all, setup as a0_setup, optimizer, evaluate
from rdma import require_rdma
from moe_baseline.token_policy import next_token_limit
from moe_baseline.data_stream import DenseReferenceStream, global_fingerprint

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline")


def setup():
    rank, world, device = a0_setup()
    require_rdma(device)
    return rank, world, device


def release_identity():
    release = json.loads((HERE / "release.json").read_text())
    for filename, expected in release.items():
        path = Path(filename)
        if not path.is_absolute():
            path = HERE / path
        if digest(path) != expected:
            raise RuntimeError(f"Frozen release mismatch: {path}")
    return digest(HERE / "release.json")


def run(args):
    release = release_identity()
    rank,world,device=setup(); assert world==4
    cfg=json.loads(Path(args.config).read_text()); assert cfg['world_size']==world
    seed_all(cfg['seed']); run_dir=Path(args.run_dir)
    if rank==0: run_dir.mkdir(parents=True,exist_ok=args.resume)
    dist.barrier()
    if rank==0:
        verify_args=dict(manifest_path=cfg['data_manifest_path'],expected_sha256=cfg['data_manifest_sha256'])
        data=verify_frozen_training_view(data_dir=cfg['data_dir'],**verify_args)
        val=verify_frozen_validation_view(data_dir=cfg['validation_dir'],**verify_args)
        tok=fingerprint_tokenizer(cfg['tokenizer_name_or_path'],require_local=True)
        _atomic_json_dump(dict(training=data,validation=val,tokenizer=tok,heldout=verify_heldout()),run_dir/'data_identity.json')
    dist.barrier()
    model = Student(MoeConfig.from_dict(cfg["model"]))
    counts = model.budget()
    assert counts["total"] == cfg["expected_parameters"], counts
    initial=ROOT/'inputs/initial_state.pt'
    ident=json.loads((ROOT/'inputs/initial_identity.json').read_text())
    if rank==0: assert digest(initial)==ident['sha256']
    dist.barrier()
    if not args.resume:
        state = torch.load(initial, map_location="cpu", weights_only=False, mmap=True)
        assert state["model_config"] == json.loads((ROOT / "configs/formal.json").read_text())["model"]
        assert state["seed"] == cfg["seed"]
        model.load_a0_initial(state["model"])
        del state
    teacher = Teacher(cfg["teacher"], device)
    model.to(device); opt,sched=optimizer(model,cfg)
    context=ParallelContext(rank,world)
    contract=json_digest(dict(config=cfg, release_sha256=release));step=tokens=epoch=cursor=0
    resume_root=run_dir
    resume_contract=contract
    if args.resume:
        pointer = json.loads((resume_root / "latest_checkpoint.json").read_text())
        checkpoint = resume_root / pointer["path"]
        restored=load_training_checkpoint(value=str(checkpoint),model=model,optimizer=opt,
            scheduler=sched,parallel_context=context,expected_training_contract_sha256=resume_contract)
        step,tokens=restored['optimizer_step'],restored['tokens_seen']
        epoch,cursor=restored['epoch'],restored['batch_in_epoch']
        # Retain any uncommitted metric tail under an explicit resume segment.
    dataset=BinaryTokenDataset(cfg['data_dir'],2048,max_tokens=cfg['unique_data_tokens'])
    valset=BinaryTokenDataset(cfg['validation_dir'],2048)
    stream=DenseReferenceStream(dataset,cfg,rank,cursor,epoch)
    if args.resume:
        wanted=restored['extra_training_state']['lane_states'][rank]
        assert stream.state()==wanted,(stream.state(),wanted)
    ddp=DDP(model,device_ids=[device.index],broadcast_buffers=False,find_unused_parameters=False,
            gradient_as_bucket_view=True,bucket_cap_mb=25)
    comm_times=[]
    def comm_hook(_,bucket):
        tick=time.monotonic(); buf=bucket.buffer().div_(world)
        fut=dist.all_reduce(buf,async_op=True).get_future()
        def done(f):
            comm_times.append(time.monotonic()-tick); return f.value()[0]
        return fut.then(done)
    ddp.register_comm_hook(None,comm_hook)
    # DDP construction may perform bookkeeping; restore RNG once more on resume.
    if args.resume:
        from dense_sae.checkpoint import restore_rng_state
        ck=Path(json.loads((resume_root/'latest_checkpoint.json').read_text())['path'])
        restore_rng_state(torch.load(resume_root/ck/f'rng_rank_{rank:05d}.pt',map_location='cpu',weights_only=False))
    else:
        from dense_sae.checkpoint import restore_rng_state
        rng = torch.load(ROOT / f"inputs/rng_rank_{rank:05d}.pt", map_location="cpu", weights_only=False)
        local_devices = torch.cuda.device_count()
        first_lane = rank - device.index
        rng["torch_cuda"] = rng["torch_cuda"][first_lane:first_lane + local_devices]
        assert len(rng["torch_cuda"]) == local_devices
        restore_rng_state(rng)
    if args.resume:
        saved_rng=torch.load(resume_root/ck/f'rng_rank_{rank:05d}.pt',map_location='cpu',weights_only=False)
        current_rng=capture_rng_state()
        assert torch.equal(current_rng['torch_cpu'],saved_rng['torch_cpu'])
        assert all(torch.equal(a,b) for a,b in zip(current_rng['torch_cuda'],saved_rng['torch_cuda']))
        assert current_rng['python']==saved_rng['python']
        assert np.array_equal(current_rng['numpy'][1],saved_rng['numpy'][1])
        assert current_rng['numpy'][0]==saved_rng['numpy'][0] and current_rng['numpy'][2:]==saved_rng['numpy'][2:]
        _atomic_json_dump(dict(rank=rank,optimizer_step=step,tokens_seen=tokens,
            data_state=stream.state(),RNG_exact=True,learning_rates=[g['lr'] for g in opt.param_groups]),
            run_dir/f'restored_rank_{rank:05d}.json')
    tbdir=run_dir/'tensorboard'
    if args.resume:tbdir=tbdir/f'resume_from_update_{step:08d}_{time.time_ns()}'
    writer=SummaryWriter(str(tbdir)) if rank==0 else None
    if rank==0:
        _atomic_json_dump(dict(config=cfg,parameters=counts,contract_sha256=contract,
            initial_identity=ident,release_sha256=release,rank_world=world,host=socket.gethostname()),run_dir/'resolved_config.json')
    monitor=PreemptionMonitor(run_dir/'PREEMPT'); monitor.install()
    segment=f'resume_{step:08d}' if args.resume else 'initial'
    if rank==0 and args.resume and (run_dir/'metrics.jsonl').exists():
        # Check the durable tail before rewriting a potentially multi-GB trace.
        from heldout import last_jsonl_row
        trace = run_dir / "metrics.jsonl"
        if last_jsonl_row(trace)["optimizer_step"] > step:
            stamp = time.time_ns()
            temporary = run_dir / f"metrics.{stamp}.tmp"
            uncommitted = run_dir / f"uncommitted_metrics_{stamp}.jsonl"
            with trace.open() as source, temporary.open("x") as kept, uncommitted.open("x") as tail:
                for line in source:
                    payload = json.loads(line)
                    destination = tail if payload["optimizer_step"] > step else kept
                    destination.write(line)
            temporary.replace(trace)
    last_save=time.monotonic(); last_saved_step=-1
    stop=args.stop_step if args.stop_step is not None else cfg['max_steps']
    target_tokens=cfg['target_tokens']
    milestones=cfg['milestone_tokens']
    def save(kind='recovery', milestone_target=None):
        nonlocal last_saved_step,last_save
        states=[None]*world;dist.all_gather_object(states,stream.state())
        path,sec=save_training_checkpoint(run_dir=run_dir,model=model,optimizer=opt,scheduler=sched,
            optimizer_step=step,tokens_seen=tokens,epoch=stream.epoch,batch_in_epoch=stream.progress,
            parallel_context=context,reason='token_milestone' if kind=='milestone' else 'periodic_or_preemption',
            keep_last_n=2,checksum=True,checkpoint_kind=kind,
            milestone_target_tokens=milestone_target if kind=='milestone' else None,
            extra_training_state=dict(training_contract_sha256=contract,lane_states=states,
                global_valid_tokens_per_update=262144,initial_identity=ident,load_bias_rate=cfg['model']['load_bias_update_rate'],model_config=cfg['model'],data_order=cfg['data_order'],parent_frozen_sources_sha256=digest(ROOT/'audit/frozen_sources.json'),release_sha256=release))
        last_save=time.monotonic();last_saved_step=step
        return str(path),sec
    if not args.resume:
        assert step==tokens==stream.progress==stream.epoch==0
        assert len(opt.state)==0 and all(float(b.moe.load_bias.abs().max())==0 and int(b.moe.load_bias_updates)==0 for b in model.blocks)
        if rank==0:
            _atomic_json_dump(dict(status='FRESH_A0_PROJECTED_AND_EXTENDED_INITIAL',seed=cfg['seed'],initial_sha256=ident['sha256'],optimizer_state_entries=0,scheduler=sched.state_dict(),learning_rate=opt.param_groups[0]['lr'],bias_zero=True,token_counter=0,update_counter=0,data=stream.state()),run_dir/'fresh_start_receipt.json')
        if args.save_initial:save('milestone',0)
    expected_history=json.loads((ROOT/'audit/dense10b_expected_fingerprints.json').read_text()) if cfg['enforce_dense_history'] else None
    if args.evaluate and step==0:
        v=evaluate(model,valset,cfg,rank,device)
        if rank==0:append(run_dir/'validation.jsonl',dict(optimizer_step=0,tokens_seen=0,**v))
    model.train();started=time.monotonic()
    while step<stop and tokens<target_tokens:
        update_limit=next_token_limit(tokens,target_tokens,milestones,cfg['global_valid_tokens_per_update'])
        batches,ids=stream.batches(cfg['micro_batch_size'],update_limit);assert len(batches)==cfg['gradient_accumulation_steps']
        all_ids=[None]*world;dist.all_gather_object(all_ids,ids)
        assert len(set(i for rows in all_ids for i in rows))==128
        count=sum(int((y!=-100).sum()) for _,y in batches)
        total=torch.tensor(count,device=device,dtype=torch.long);dist.all_reduce(total)
        assert int(total)==update_limit
        local_mask=torch.cat([y.ne(-100) for _,y in batches],dim=0).to(device)
        all_mask=[torch.empty_like(local_mask) for _ in range(world)]
        dist.all_gather(all_mask,local_mask)
        batch_hash,batch_min,batch_max,eligible_count=global_fingerprint(all_ids,torch.cat(all_mask).cpu().numpy())
        assert eligible_count==int(total)
        if expected_history is not None and step<len(expected_history):
            reference=expected_history[step]
            assert [batch_hash,int(total),tokens+int(total)]==reference,(step+1,'Actual batch/mask differs from historical Dense')
        torch.cuda.synchronize();tick=time.monotonic();comm_times.clear();opt.zero_grad(set_to_none=True)
        model.begin_load_step();loss_sum=torch.zeros((),device=device,dtype=torch.float64)
        lr=opt.param_groups[0]['lr'];before=model.blocks[0].moe.router.weight.detach().clone()
        parts=torch.zeros(3,device=device,dtype=torch.float64)
        teacher_events=[]
        for i,(x,y) in enumerate(batches):
            sync=ddp.no_sync() if i+1<len(batches) else nullcontext()
            with sync:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    ids=x.to(device)
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    begin.record(); targets=teacher(ids); end.record(); teacher_events.append((begin,end))
                    out=ddp(input_ids=ids,target_ids=y.to(device),teacher=targets)
                    loss=out.objective*(world/int(total))
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                loss.backward()
            loss_sum+=out.lm_loss_sum.detach().double()
            parts+=torch.stack([out.kl.detach(),out.rep.detach(),out.objective.detach()]).double()
        router_norms=[float(b.moe.router.weight.grad.float().norm()) for b in model.blocks]
        if not all(math.isfinite(v) and v>0 for v in router_norms):raise RuntimeError('Router lacks finite main-task gradient')
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradients')
        opt.step();sched.step()
        collective_tick=time.monotonic();load=list(model.end_load_step().values())
        assert all(row['valid_tokens']==int(total) and row['dropped_assignments']==0 for row in load)
        dist.all_reduce(loss_sum);dist.all_reduce(parts)
        control_seconds=time.monotonic()-collective_tick
        changed=float((model.blocks[0].moe.router.weight.detach()-before).abs().max())
        if lr>0 and changed==0:raise RuntimeError('Nonzero-LR optimizer update did not change router')
        memory_peak=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=device,dtype=torch.float64)
        dist.all_reduce(memory_peak,op=dist.ReduceOp.MAX)
        torch.cuda.synchronize();seconds=time.monotonic()-tick
        seconds_t=torch.tensor(seconds,device=device);dist.all_reduce(seconds_t,op=dist.ReduceOp.MAX);seconds=float(seconds_t)
        step+=1;tokens+=int(total)
        row=dict(optimizer_step=step,tokens_seen=tokens,effective_tokens_per_update=int(total),
            lm_loss=float(loss_sum/total),total_loss=float(parts[2]/total),kl=float(parts[0]/total),rep=float(parts[1]/total),teacher_encoder_seconds=sum(a.elapsed_time(b) for a,b in teacher_events)/1000,learning_rate=lr,
            learning_rate_next=opt.param_groups[0]['lr'],step_seconds=seconds,
            valid_tokens_per_second=int(total)/seconds,gradient_norm=float(norm),router_gradient_norms=router_norms,
            router_parameter_max_change=changed,layers=load,global_sample_ids=all_ids,
            global_sample_id_sha256=json_digest(all_ids),global_sample_mask_sha256=batch_hash,global_sample_index_min=batch_min,global_sample_index_max=batch_max,global_eligible_tokens=eligible_count,data_epoch=stream.epoch,updates_in_epoch=stream.progress,
            peak_allocated_gib=float(memory_peak[0])/2**30,
            peak_reserved_gib=float(memory_peak[1])/2**30,
            ddp_bucket_latency_sum_seconds=sum(comm_times),control_collective_seconds=control_seconds,
            communication_boundary='DDP bucket elapsed latencies can overlap compute/each other; not additive critical-path time',
            elapsed_seconds=time.monotonic()-started,segment=segment)
        if rank==0:
            append(run_dir/'metrics.jsonl',row)
            for axis,value in [('tokens',tokens),('updates',step)]:
                writer.add_scalar(axis+'/train_lm_loss',row['lm_loss'],value)
                writer.add_scalar(axis+'/train_total_loss',row['total_loss'],value)
            for name,value in [('learning_rate',lr),('performance/valid_tokens_per_second',row['valid_tokens_per_second']),('memory/peak_allocated_gib',row['peak_allocated_gib']),('memory/peak_reserved_gib',row['peak_reserved_gib'])]:writer.add_scalar('updates/'+name,value,step)
            writer.add_scalar('progress/tokens_seen',tokens,step);writer.add_scalar('progress/optimizer_step',step,tokens)
            writer.add_scalar('progress/effective_tokens_per_update',int(total),step)
            for l,m in enumerate(load):
                for tag,value in [('routing_entropy',m['routing_entropy']),('selected_raw_probability_mass',m['selected_raw_probability_mass']),('router_gradient_norm',router_norms[l])]:writer.add_scalar(f'updates/layer_{l}/'+tag,value,step)
                for e, _ in enumerate(m['expert_counts']):
                    writer.add_scalar(f'updates/layer_{l}/expert_{e}/load',m['load_fraction'][e],step)
                    writer.add_scalar(f'updates/layer_{l}/expert_{e}/bias',m['bias_next'][e],step)
                    writer.add_scalar(f'updates/layer_{l}/expert_{e}/raw_probability',m['raw_probability_mean'][e],step)
            writer.flush();print('PROGRESS',json.dumps({k:row[k] for k in ['optimizer_step','tokens_seen','lm_loss','learning_rate','router_parameter_max_change','step_seconds','valid_tokens_per_second','peak_allocated_gib','peak_reserved_gib']}),flush=True)
        if args.evaluate and (step%cfg['validation_every_updates']==0 or tokens in milestones):
            v=evaluate(model,valset,cfg,rank,device)
            if rank==0:
                append(run_dir/'validation.jsonl',dict(optimizer_step=step,tokens_seen=tokens,**v))
                writer.add_scalar('tokens/validation_lm_loss',v['lm_loss'],tokens)
                writer.add_scalar('updates/validation_lm_loss',v['lm_loss'],step);writer.flush()
        requested=torch.tensor(int(monitor.local_requested()),device=device);dist.all_reduce(requested,op=dist.ReduceOp.MAX)
        due=(step%cfg['checkpoint_every_updates']==0)
        milestone_due=tokens in milestones
        if milestone_due:
            save("milestone", tokens)
            if args.evaluate and tokens in cfg["full_heldout_milestone_tokens"]:
                evaluate_heldout(model, run_dir, step, tokens, rank, world, device)
        due_t=torch.tensor(int(due),device=device);dist.all_reduce(due_t,op=dist.ReduceOp.MAX)
        if step<stop and tokens<target_tokens and not milestone_due and (int(due_t) or int(requested)):save()
        if int(requested) and step<stop and tokens<target_tokens:
            if rank==0:writer.close()
            dist.destroy_process_group();return 75
    if args.stop_step is None and tokens!=target_tokens:
        raise RuntimeError('Safety update ceiling reached before exact 50B target')
    path=None
    if args.save_final:
        if last_saved_step==step:
            path=str(run_dir/json.loads((run_dir/'latest_checkpoint.json').read_text())['path'])
        else:path,save_seconds=save('milestone' if tokens==target_tokens else 'recovery',tokens if tokens==target_tokens else None)
    if args.evaluate:
        v=evaluate(model,valset,cfg,rank,device)
        if rank==0:append(run_dir/'validation.jsonl',dict(optimizer_step=step,tokens_seen=tokens,**v))
    if rank==0:
        writer.close();_atomic_json_dump(dict(status='COMPLETE' if tokens==target_tokens else 'BOUNDED_TEST_COMPLETE',optimizer_step=step,tokens_seen=tokens,
            checkpoint=path,seconds=time.monotonic()-started),run_dir/'completion.json')
    dist.barrier();dist.destroy_process_group();return 0


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--run-dir',required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--save-initial',action='store_true')
    p.add_argument('--stop-step',type=int);p.add_argument('--save-final',action='store_true')
    p.add_argument('--evaluate',action='store_true')
    raise SystemExit(run(p.parse_args()))
