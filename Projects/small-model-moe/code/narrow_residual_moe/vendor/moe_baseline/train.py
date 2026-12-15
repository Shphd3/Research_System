"""Counted DDP baseline; Dense data/checkpoint components are frozen in vendor/."""
import os
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import random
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
from moe_baseline.model import MoeConfig, DenseAlignedMoE
from moe_baseline.token_policy import next_token_limit
from moe_baseline.data_stream import DenseReferenceStream, global_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def append(path, row):
    with Path(path).open('a') as f:
        f.write(json.dumps(row, sort_keys=True) + '\n'); f.flush(); os.fsync(f.fileno())


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup():
    local = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return dist.get_rank(), dist.get_world_size(), torch.device('cuda', local)


def optimizer(model, cfg):
    matrices = [p for p in model.parameters() if p.ndim >= 2]
    norms = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=matrices, weight_decay=cfg['weight_decay']),
        dict(params=norms, weight_decay=0.)], lr=cfg['learning_rate'],
        betas=tuple(cfg['betas']), eps=cfg['epsilon'], fused=cfg['fused_optimizer'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt,
        lambda s: min(1., s/cfg['warmup_steps']))
    return opt, sched


def parameter_probe(model):
    values=[]
    for p in model.parameters():
        f=p.detach().flatten(); n=min(8, f.numel())
        ix=torch.arange(n,device=f.device)*(f.numel()-1)//max(n-1,1)
        values.extend(f[ix].float().cpu().tolist())
    return values


@torch.no_grad()
def evaluate(model, dataset, cfg, rank, device):
    was=model.training; model.eval()
    before=[b.moe.load_bias.clone() for b in model.blocks]
    totals=torch.zeros(2, dtype=torch.float64, device=device)
    # Fixed Dense validation prefix: 32 sequences regardless of training microbatch.
    ids=list(range(rank*8,rank*8+8)); micro=cfg['eval_micro_batch_size']
    for start in range(0,len(ids),micro):
        pairs=[dataset[i] for i in ids[start:start+micro]]
        x,y=[torch.stack([p[k] for p in pairs]).to(device) for k in [0,1]]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            o=model(input_ids=x,target_ids=y)
        totals+=torch.stack([o.lm_loss_sum.double(),o.lm_tokens.double()])
    dist.all_reduce(totals)
    assert all(torch.equal(v,b.moe.load_bias) for v,b in zip(before,model.blocks))
    model.train(was)
    return dict(lm_loss=float(totals[0]/totals[1]),valid_tokens=int(totals[1]),
                sequences=32,bias_unchanged=True)


def run(args):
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
        _atomic_json_dump(dict(training=data,validation=val,tokenizer=tok),run_dir/'data_identity.json')
    dist.barrier()
    model=DenseAlignedMoE(MoeConfig.from_dict(cfg['model']))
    counts=model.parameter_counts(); assert counts['total']==507988992,counts
    initial=ROOT/'inputs/initial_state.pt'
    ident=json.loads((ROOT/'inputs/initial_identity.json').read_text())
    if rank==0: assert digest(initial)==ident['sha256']
    dist.barrier()
    state=torch.load(initial,map_location='cpu',weights_only=False)
    assert state['model_config']==cfg['model'] and state['seed']==cfg['seed']
    model.load_state_dict(state['model']);del state
    model.to(device); opt,sched=optimizer(model,cfg)
    context=ParallelContext(rank,world)
    contract=json_digest(cfg);step=tokens=epoch=cursor=0
    resume_root=run_dir
    resume_contract=contract
    if args.resume:
        restored=load_training_checkpoint(value=str(resume_root),model=model,optimizer=opt,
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
        restore_rng_state(torch.load(ROOT/f'inputs/rng_rank_{rank:05d}.pt',map_location='cpu',weights_only=False))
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
            initial_identity=ident,rank_world=world,host=socket.gethostname()),run_dir/'resolved_config.json')
    monitor=PreemptionMonitor(run_dir/'PREEMPT'); monitor.install()
    segment=f'resume_{step:08d}' if args.resume else 'initial'
    if rank==0 and args.resume and (run_dir/'metrics.jsonl').exists():
        rows=[json.loads(x) for x in (run_dir/'metrics.jsonl').read_text().splitlines()]
        tail=[x for x in rows if x['optimizer_step']>step]
        if tail:
            _atomic_json_dump(tail,run_dir/f'uncommitted_metrics_{time.time_ns()}.json')
            tmp=run_dir/'metrics.reconcile.tmp';tmp.write_text(''.join(json.dumps(x)+'\n' for x in rows if x['optimizer_step']<=step));tmp.replace(run_dir/'metrics.jsonl')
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
                global_valid_tokens_per_update=262144,initial_identity=ident,load_bias_rate=cfg['model']['load_bias_update_rate'],model_config=cfg['model'],data_order=cfg['data_order'],frozen_sources_sha256=digest(ROOT/'audit/frozen_sources.json')))
        last_save=time.monotonic();last_saved_step=step
        return str(path),sec
    if not args.resume:
        assert step==tokens==stream.progress==stream.epoch==0
        assert len(opt.state)==0 and all(float(b.moe.load_bias.abs().max())==0 and int(b.moe.load_bias_updates)==0 for b in model.blocks)
        if rank==0:
            _atomic_json_dump(dict(status='FRESH_COMMON_INITIAL',seed=cfg['seed'],initial_sha256=ident['sha256'],optimizer_state_entries=0,scheduler=sched.state_dict(),learning_rate=opt.param_groups[0]['lr'],bias_zero=True,token_counter=0,update_counter=0,data=stream.state()),run_dir/'fresh_start_receipt.json')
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
        for i,(x,y) in enumerate(batches):
            sync=ddp.no_sync() if i+1<len(batches) else nullcontext()
            with sync:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=ddp(input_ids=x.to(device),target_ids=y.to(device))
                    loss=out.lm_loss_sum*(world/int(total))
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                loss.backward()
            loss_sum+=out.lm_loss_sum.detach().double()
        router_norms=[float(b.moe.router.weight.grad.float().norm()) for b in model.blocks]
        if not all(math.isfinite(v) and v>0 for v in router_norms):raise RuntimeError('Router lacks finite main-task gradient')
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradients')
        opt.step();sched.step()
        collective_tick=time.monotonic();load=list(model.end_load_step().values())
        assert all(row['valid_tokens']==int(total) and row['dropped_assignments']==0 for row in load)
        dist.all_reduce(loss_sum)
        control_seconds=time.monotonic()-collective_tick
        changed=float((model.blocks[0].moe.router.weight.detach()-before).abs().max())
        if lr>0 and changed==0:raise RuntimeError('Nonzero-LR optimizer update did not change router')
        memory_peak=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=device,dtype=torch.float64)
        dist.all_reduce(memory_peak,op=dist.ReduceOp.MAX)
        torch.cuda.synchronize();seconds=time.monotonic()-tick
        seconds_t=torch.tensor(seconds,device=device);dist.all_reduce(seconds_t,op=dist.ReduceOp.MAX);seconds=float(seconds_t)
        step+=1;tokens+=int(total)
        row=dict(optimizer_step=step,tokens_seen=tokens,effective_tokens_per_update=int(total),
            lm_loss=float(loss_sum/total),total_loss=float(loss_sum/total),learning_rate=lr,
            learning_rate_next=opt.param_groups[0]['lr'],step_seconds=seconds,
            valid_tokens_per_second=int(total)/seconds,gradient_norm=float(norm),router_gradient_norms=router_norms,
            router_parameter_max_change=changed,layers=load,global_sample_ids=all_ids,
            global_sample_id_sha256=json_digest(all_ids),global_sample_mask_sha256=batch_hash,global_sample_index_min=batch_min,global_sample_index_max=batch_max,global_eligible_tokens=eligible_count,data_epoch=stream.epoch,updates_in_epoch=stream.progress,
            peak_allocated_gib=float(memory_peak[0])/2**30,
            peak_reserved_gib=float(memory_peak[1])/2**30,
            ddp_bucket_latency_sum_seconds=sum(comm_times),control_collective_seconds=control_seconds,
            communication_boundary='DDP bucket elapsed latencies can overlap compute/each other; not additive critical-path time',
            elapsed_seconds=time.monotonic()-started,segment=segment)
        if args.probes:row['parameter_probe']=parameter_probe(model)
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
                for e in range(8):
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
        if milestone_due:save('milestone',tokens)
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
    p.add_argument('--evaluate',action='store_true');p.add_argument('--probes',action='store_true')
    raise SystemExit(run(p.parse_args()))
