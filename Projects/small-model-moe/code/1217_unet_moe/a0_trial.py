"""Four-rank A0 replication. Shared historical data, optimizer and exact mask sequence."""
from universal import *
from a0_inputs import BASE,config
from a0_eval import heldout
from a0_bridge import LayerRead,budget
from moe_baseline.train import setup,seed_all,optimizer,parameter_probe,json_digest,append,evaluate
from moe_baseline.data_stream import DenseReferenceStream,global_fingerprint
from moe_baseline.token_policy import next_token_limit
from dense_sae.data import BinaryTokenDataset
from dense_sae.checkpoint import save_training_checkpoint,load_training_checkpoint,PreemptionMonitor
from dense_sae.distributed_context import ParallelContext
from dense_sae.data_contract import verify_frozen_training_view,verify_frozen_validation_view
from dense_sae.tokenizer_contract import fingerprint_tokenizer
from contextlib import nullcontext
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
import torch,torch.distributed as dist
import math,gc,socket

def check_identity(cfg,d):
    args=dict(manifest_path=cfg['data_manifest_path'],expected_sha256=cfg['data_manifest_sha256'])
    record=dict(training=verify_frozen_training_view(data_dir=cfg['data_dir'],**args),
            validation=verify_frozen_validation_view(data_dir=cfg['validation_dir'],**args),
            tokenizer=fingerprint_tokenizer(cfg['tokenizer_name_or_path'],require_local=True))
    save(d/'data_identity.json',record)

def log_events(w,r):
    t=r['tokens_seen'];s=r['optimizer_step']
    for axis,z in [('tokens',t),('updates',s)]:
        for name in ['lm_loss','total_loss']:w.add_scalar(axis+'/train_'+name,r[name],z)
    for name in ['learning_rate','gradient_norm','valid_tokens_per_second','peak_allocated_gib','peak_reserved_gib']:
        w.add_scalar('updates/'+name,r[name],s)
    w.add_scalar('progress/tokens_seen',t,s);w.add_scalar('progress/optimizer_step',s,t)
    w.add_scalar('progress/effective_tokens_per_update',r['effective_tokens_per_update'],s)
    for j,block in enumerate(r['layers']):
        w.add_scalar(f'updates/layer_{j}/router_gradient_norm',r['router_gradient_norms'][j],s)
        for k in ['routing_entropy','selected_raw_probability_mass']:
            w.add_scalar(f'updates/layer_{j}/'+k,block[k],s)
        for e,(a,b) in enumerate(zip(block['load_fraction'],block['bias_next'],strict=True)):
            w.add_scalar(f'updates/layer_{j}/expert_{e}/load',a,s)
            w.add_scalar(f'updates/layer_{j}/expert_{e}/bias',b,s)
    if s<=5 or s%10==0:w.flush()

def main(tag,mode):
    rank,world,device=setup()
    assert world==4 and '5090' in torch.cuda.get_device_name()
    spec=read(tag+'.json')
    cfg=spec['train']
    assert cfg==config(spec['variant']) and mode in ('engineering','train')
    root=Path(os.environ['OUT'])/mode
    if rank==0:
        root.mkdir()
        check_identity(cfg,root)
    dist.barrier()
    identity=read(BASE/'initial.json')
    initial=Path(identity['path'])
    if rank==0:assert sha(initial)==identity['sha256']
    dist.barrier()
    seed_all(cfg['seed'])
    model=LayerRead(cfg['model'],cfg['arm'],cfg['window'])
    params=model.parameter_counts()
    assert params==identity['parameters'] and params['total']==507988992
    state=torch.load(initial,map_location='cpu',weights_only=False)
    assert state['model_config']==cfg['model'] and state['seed']==cfg['seed']
    model.load_state_dict(state['model'],strict=True)
    del state
    assert all(torch.count_nonzero(b.moe.load_bias)==0 for b in model.blocks)
    model.config.gradient_checkpointing=cfg['rematerialize_first_seven']
    model.to(device)
    opt,sched=optimizer(model,cfg)
    context=ParallelContext(rank,world)
    contract=json_digest(cfg)
    expected=read(BASE/'batches.json')
    train=BinaryTokenDataset(cfg['data_dir'],2048,max_tokens=cfg['unique_data_tokens'])
    val=BinaryTokenDataset(cfg['validation_dir'],2048)
    stream=DenseReferenceStream(train,cfg,rank)
    ddp=DDP(model,device_ids=[device.index],broadcast_buffers=False,find_unused_parameters=False,
            gradient_as_bucket_view=True,bucket_cap_mb=25)
    # Same averaged DDP reduction as the historical trainer.
    def reduce(_,bucket):
        promise=dist.all_reduce(bucket.buffer().div_(world),async_op=True).get_future()
        return promise.then(lambda f:f.value()[0])
    ddp.register_comm_hook(None,reduce)
    writer=SummaryWriter(str(root/'tensorboard')) if rank==0 else None
    if rank==0:
        save(root/'source.json',dict(model=cfg,identity=identity,params=params,contract=contract,
             budget=budget(model.config,cfg['arm'],cfg['window']),torch=str(torch.__version__),
             driver=torch.version.cuda,host=socket.gethostname(),world=world))
    monitor=PreemptionMonitor(root/'PREEMPT')
    monitor.install()
    cursor=total=0
    stage_dir=Path(os.environ['A0_TMP']) if mode=='engineering' else root
    def checkpoint(kind='recovery'):
        states=[None]*world
        dist.all_gather_object(states,stream.state())
        h,seconds=save_training_checkpoint(run_dir=stage_dir,model=model,optimizer=opt,scheduler=sched,
            optimizer_step=cursor,tokens_seen=total,epoch=stream.epoch,batch_in_epoch=stream.progress,
            parallel_context=context,reason=mode,keep_last_n=cfg['keep_last_n_checkpoints'],checksum=True,
            checkpoint_kind=kind,milestone_target_tokens=total if kind=='milestone' else None,
            extra_training_state=dict(training_contract_sha256=contract,lane_states=states,
                    initial_identity=identity,model_config=cfg['model'],arm=cfg['arm'],window=cfg['window']))
        if rank==0:
            append(root/'checkpoints.jsonl',dict(path=str(h),kind=kind,step=cursor,tokens=total,
                         seconds=seconds,manifest=read(Path(h)/'manifest.json')))
            writer.flush()
            print('saved',cursor,total,seconds,flush=True)
        return h
    def restore(h):
        nonlocal cursor,total,stream
        opt.zero_grad(set_to_none=True)
        a=load_training_checkpoint(value=str(h),model=model,optimizer=opt,scheduler=sched,
            parallel_context=context,expected_training_contract_sha256=contract)
        cursor=int(a['optimizer_step']);total=int(a['tokens_seen'])
        stream=DenseReferenceStream(train,cfg,rank,a['batch_in_epoch'],a['epoch'])
        assert stream.state()==a['extra_training_state']['lane_states'][rank]
        assert total==expected[cursor-1][2]
        assert all(b.moe.load_bias_updates.item()==cursor for b in model.blocks)
        gc.collect()
    if mode=='train' and 'resume_from' in spec:restore(spec['resume_from'])
    if mode=='engineering':
        checked=evaluate(model,val,cfg,rank,device)
        if rank==0:save(root/'prefix_eval.json',checked)
    start=time.monotonic()
    def update(record=True):
        nonlocal cursor,total
        n=next_token_limit(total,cfg['target_tokens'],cfg['milestone_tokens'],cfg['global_valid_tokens_per_update'])
        batches,ids=stream.batches(cfg['micro_batch_size'],n)
        assert len(batches)==cfg['gradient_accumulation_steps']
        all_ids=[None]*world;dist.all_gather_object(all_ids,ids)
        mask=torch.cat([y.ne(-100) for x,y in batches]).to(device)
        global_mask=[torch.empty_like(mask) for _ in range(world)]
        dist.all_gather(global_mask,mask)
        sig,low,high,count=global_fingerprint(all_ids,torch.cat(global_mask).cpu().numpy())
        ds=json_digest(all_ids)
        lr=opt.param_groups[0]['lr']
        E=expected[cursor]
        assert n==count and [sig,n,total+n]==E[:3] and ds==E[5] and abs(lr-E[3])<1e-12,(cursor,lr,E)
        torch.cuda.synchronize()
        tick=time.monotonic()
        opt.zero_grad(set_to_none=True)
        model.begin_load_step()
        summed=torch.zeros((),dtype=torch.float64,device=device)
        before=model.blocks[0].moe.router.weight.detach().clone()
        for j,(x,y) in enumerate(batches):
            with (ddp.no_sync() if j+1<len(batches) else nullcontext()):
                with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                    out=ddp(input_ids=x.to(device),target_ids=y.to(device))
                    loss=out.lm_loss_sum*(world/n)
                if not torch.isfinite(loss):raise FloatingPointError('CE')
                loss.backward()
                summed+=out.lm_loss_sum.detach().double()
        router_grad=[float(b.moe.router.weight.grad.norm()) for b in model.blocks]
        assert min(router_grad)>0. and np.isfinite(router_grad).all()
        # Check both query streams on every formal step.
        grad=model.blocks[-1].attn.q.weight.grad.reshape(16,2,2,32,-1)
        qpart=torch.linalg.vector_norm(grad.detach().float(),dim=(0,1,3,4)).tolist()
        assert len(qpart)==2 and min(qpart)>0 and np.isfinite(qpart).all()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
        opt.step();sched.step()
        loads=list(model.end_load_step().values())
        assert all(z['valid_tokens']==count and z['assignments']==2*count and z['bias_updates']==cursor+1 and z['dropped_assignments']==0 for z in loads)
        diff=float((model.blocks[0].moe.router.weight-before).detach().abs().max())
        assert (diff==0.)==(lr==0.)
        dist.all_reduce(summed)
        torch.cuda.synchronize()
        size=torch.tensor([time.monotonic()-tick,torch.cuda.max_memory_allocated()/2**30,
                           torch.cuda.max_memory_reserved()/2**30],dtype=torch.float64,device=device)
        dist.all_reduce(size,op=dist.ReduceOp.MAX)
        seconds,alloc,reserve=size.tolist()
        cursor+=1;total+=count
        l=float(summed/count)
        row=dict(optimizer_step=cursor,tokens_seen=total,effective_tokens_per_update=count,global_eligible_tokens=count,
                 lm_loss=l,total_loss=l,learning_rate=lr,gradient_norm=float(norm),router_gradient_norms=router_grad,
                 router_parameter_max_change=diff,query_gradient_norms=qpart,layers=loads,global_sample_id_sha256=ds,
                 global_sample_mask_sha256=sig,step_seconds=seconds,valid_tokens_per_second=count/seconds,
                 peak_allocated_gib=alloc,peak_reserved_gib=reserve,elapsed_seconds=time.monotonic()-start,original_a0=E[4])
        if record and rank==0:
            append(root/'metrics.jsonl',row)
            log_events(writer,row)
            if cursor<=10 or cursor%10==0 or count!=262144:print('update',cursor,total,round(l,6),lr,round(count/seconds),round(reserve,3),flush=True)
        return row
    model.train()
    if mode=='engineering':
        first=update()
        assert abs(first['lm_loss']-expected[0][4])<.12
        update()
        ck=checkpoint()
        orig=update()
        a=np.asarray(parameter_probe(model))
        restore(ck)
        rep=update(False)
        b=np.asarray(parameter_probe(model))
        delta=float(np.max(np.abs(a-b)))
        assert abs(orig['lm_loss']-rep['lm_loss'])<=1e-6 and delta<=2e-6,(orig['lm_loss'],rep['lm_loss'],delta)
        assert [x['expert_counts'] for x in orig['layers']]==[x['expert_counts'] for x in rep['layers']]
        save(root/f'replay_{rank}.json',dict(probe_values=len(a),max_abs=delta,exact_loads=True,ce=orig['lm_loss'],
             replay_ce=rep['lm_loss'],steps=cursor,tokens=total))
    else:
        while cursor<cfg['max_steps']:
            r=update()
            if cursor%cfg['validation_every_updates']==0 or total in cfg['milestone_tokens']:
                result=evaluate(model,val,cfg,rank,device)
                if rank==0:
                    append(root/'validation.jsonl',dict(step=cursor,tokens=total,**result))
                    writer.add_scalar('tokens/prefix_validation',result['lm_loss'],total)
            requested=torch.tensor(int(monitor.local_requested()),device=device)
            dist.all_reduce(requested,op=dist.ReduceOp.MAX)
            if total in cfg['milestone_tokens']:
                checkpoint('milestone')
                heldout(model,root,cursor,total,writer)
            elif cursor%cfg['checkpoint_every_updates']==0 or int(requested):
                checkpoint()
            if int(requested) and total<cfg['target_tokens']:raise RuntimeError('termination request at checkpoint')
        assert cursor==3816 and total==1000000000
    if rank==0:
        writer.close()
        save(root/'complete.json',dict(mode=mode,steps=cursor,tokens=total,seconds=time.monotonic()-start,contract=contract))
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':main(*sys.argv[1:])

