import argparse,hashlib,json,math,os,random,time
from datetime import timedelta
from pathlib import Path
import numpy as np,torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from contextlib import nullcontext
from arms import Student,ORACLE
from dense_sae.data import BinaryTokenDataset
from dense_sae.checkpoint import save_training_checkpoint,load_training_checkpoint,_atomic_json_dump
from dense_sae.distributed_context import ParallelContext
from moe_baseline.data_stream import DenseReferenceStream
from moe_baseline.token_policy import next_token_limit
from moe_baseline.model import MoeConfig
from evaluate import evaluate_milestone
from teacher import OnlineTeacher
P=Path(__file__).resolve().parent;BASE=P.parent/'20261031_dense_order_aligned_moe_baseline';MILE=[250_000_000,500_000_000,1_000_000_000,2_000_000_000,3_000_000_000]+list(range(5_000_000_000,50_000_000_001,5_000_000_000))
def run(arm,stage,stop):
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
    dist.init_process_group('nccl',timeout=timedelta(minutes=20));world=dist.get_world_size()
    assert world==4 and 'H100' in torch.cuda.get_device_name()
    random.seed(17);np.random.seed(17);torch.manual_seed(17);torch.cuda.manual_seed_all(17);dev=torch.device('cuda',local)
    cfg=json.load(open(P.parent/'1125_sd_moe/standard_5090/config.json'));model=Student(MoeConfig.from_dict(cfg['model']),arm)
    ck0=torch.load(BASE/'inputs/initial_state.pt',map_location='cpu',mmap=True,weights_only=False);assert ck0['seed']==17;model.load_a0_initial(ck0['model']);del ck0
    model.to(dev);ds=BinaryTokenDataset(cfg['data_dir'],2048,max_tokens=cfg['unique_data_tokens'])
    params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW([dict(params=[p for p in params if p.ndim>=2],weight_decay=.1),dict(params=[p for p in params if p.ndim<2],weight_decay=0.)],lr=.0003,betas=tuple(cfg['betas']),eps=cfg['epsilon'],fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,s/1000));ctx=ParallelContext(rank,world)
    out=P/'runs'/stage/arm;out.mkdir(parents=True,exist_ok=True);contract=hashlib.sha256((P/'release.sha256').read_bytes()+arm.encode()+stage.encode()).hexdigest()
    model.train();ddp=DDP(model,device_ids=[local],broadcast_buffers=False,gradient_as_bucket_view=True)
    step=tokens=epoch=progress=0
    if (out/'latest_checkpoint.json').exists():
        restored=load_training_checkpoint(value=str(out),model=model,optimizer=opt,scheduler=sched,parallel_context=ctx,expected_training_contract_sha256=contract)
        step,tokens,epoch,progress=[restored[k] for k in ('optimizer_step','tokens_seen','epoch','batch_in_epoch')]
        _atomic_json_dump(dict(step=step,tokens=tokens),out/f'restored_rank{rank}.json')
    streams=[DenseReferenceStream(ds,cfg,i,progress,epoch) for i in range(rank*(4//world),(rank+1)*(4//world))]
    teacher=OnlineTeacher()
    if arm==ORACLE:model.eval_teacher=teacher
    if rank==0:
        tb=SummaryWriter(str(out/'tensorboard'),purge_step=None);_atomic_json_dump(dict(arm=arm,world=world,seed=17,parameters=sum(p.numel() for p in model.parameters()),checkpoint_every=250,milestones=MILE,teacher='qwen35_2b_L23_IDF4',active_width=3072,target=50_000_000_000,initial_checkpoint=str(BASE/'inputs/initial_state.pt'),contract=contract,resource=os.environ.get('RESOURCE_PROFILE')),out/'configuration.json')
    else:tb=None
    def save(milestone):
        return save_training_checkpoint(run_dir=out,model=model,optimizer=opt,scheduler=sched,parallel_context=ctx,optimizer_step=step,tokens_seen=tokens,epoch=streams[0].epoch,batch_in_epoch=streams[0].progress,reason='token_milestone' if milestone else 'recovery',keep_last_n=2,checksum=True,checkpoint_kind='milestone' if milestone else 'recovery',milestone_target_tokens=tokens if milestone else None,extra_training_state={'training_contract_sha256':contract})
    while step<stop and tokens<50_000_000_000:
        start=time.monotonic();limit=next_token_limit(tokens,50_000_000_000,MILE,262144);micro=4
        batches=[];ids=[]
        for stream in streams:
            bs,ix=stream.batches(micro,limit);batches+=bs;ids+=ix
        # Store only 13 scalars per position on each rank for global masked-KL normalization.
        teacher_targets=[teacher(x) for x,y in batches] if teacher else [None]*len(batches)
        count=torch.tensor([sum(int((y!=-100).sum()) for _,y in batches),sum(int((t[...,15].bool()&(y.to(dev)!=-100)).sum()) for (_,y),t in zip(batches,teacher_targets) if t is not None)],device=dev);dist.all_reduce(count);nt,ns=count.tolist();assert nt==limit
        lam=0.
        sums=torch.zeros(2,device=dev,dtype=torch.float64);opt.zero_grad(set_to_none=True);model.begin_load_step()
        for i,((x,y),t) in enumerate(zip(batches,teacher_targets)):
            model.set_targets(t);x=x.to(dev);y=y.to(dev)
            with (ddp.no_sync() if i<len(batches)-1 else nullcontext()):
                with torch.autocast('cuda',dtype=torch.bfloat16):res=ddp(input_ids=x,target_ids=y)
                lm=res.lm_loss_sum;kl=lm.new_zeros(())
                objective=lm*(world/nt)+kl*(lam*world/max(1,ns));objective.backward()
            sums+=torch.stack([lm.detach().double(),kl.detach().double()])
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();sched.step();loads=model.end_load_step()
        dist.all_reduce(sums);assert torch.isfinite(sums).all()
        step+=1;tokens+=nt;torch.cuda.synchronize();sec=torch.tensor(time.monotonic()-start,device=dev);dist.all_reduce(sec,op=dist.ReduceOp.MAX)
        if rank==0:
            loss=float(sums[0]/nt);kl=float(sums[1]/max(1,ns));rec=dict(step=step,tokens=tokens,loss=loss,total_loss=loss+lam*kl,kl=kl,teacher_aligned=ns,lambda_t=lam,grad_norm=float(norm),tokens_per_second=nt/float(sec),loads=loads,time=time.time())
            with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n');f.flush()
            for axis,v in [('updates',step),('tokens',tokens)]:
                for key in ['loss','total_loss']:tb.add_scalar(axis+'/train_'+('lm_loss' if key=='loss' else key),rec[key],v)
            tb.add_scalar('updates/valid_tokens_per_second',rec['tokens_per_second'],step)
            print(arm,step,tokens,round(loss,4),round(rec['tokens_per_second']),flush=True)
        if tokens in MILE or step in [5,20,50] or step%250==0:save(tokens in MILE)
        if tokens in MILE:
            evaluate_milestone(model,rank,dev,out,tokens,step,tb)
            if rank==0:
                from milestone_scores import compare
                compare(out,step,tokens)
            dist.barrier()
    if rank==0:tb.close()
    dist.destroy_process_group()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=[ORACLE]);p.add_argument('stage');p.add_argument('stop',type=int);a=p.parse_args();run(a.arm,a.stage,a.stop)
