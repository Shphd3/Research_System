"""Paired DCLM continuation with localized one-sided gradient conflict correction."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path('/data/250010109/MoE_Router/experiments/1203_attention_encoder_split')
SEEDS = (17, 29, 43)
STEPS = 512
FIRST_ROW = 12288
LR = .00025


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    d=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            d.update(block)
    return d.hexdigest()


def save(path,doc):
    temp=path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n');os.replace(temp,path)


def read(path):
    return json.loads(path.read_text())


def source(root):
    path=root/'source/train.py';s=importlib.util.spec_from_file_location('e06_conflict_base',path)
    model=importlib.util.module_from_spec(s);s.loader.exec_module(model)
    return model


class ExtraWindows:
    def __init__(self, args, initial):
        src=np.memmap(args.train_bin,mode='r',dtype='<u4'); seq=args.seq
        n=STEPS*args.batch
        self.ids=np.array(src[FIRST_ROW*seq:(FIRST_ROW+n)*seq+1],dtype=np.int64)
        if len(self.ids)!=n*seq+1 or self.ids.max()>=args.vocab:
            raise ValueError('Continuation stream not available in declared tokenizer unit')
        self.bins=torch.tensor(initial.bins,device='cuda',dtype=torch.long)
        self.order=np.random.default_rng(83171+args.seed).permutation(n)
        self.batch=args.batch; self.within=np.arange(seq+1); self.seq=seq
        self.receipt={'first_absolute_row':FIRST_ROW,'last_absolute_row':FIRST_ROW+n-1,'windows':n,
            'source_train_bin':args.train_bin,'prediction_targets':len(self.ids)-1,
            'first_target_index':FIRST_ROW*seq+1,'last_target_index':(FIRST_ROW+n)*seq,
            'packed_le_u32_sha256':hashlib.sha256(self.ids.astype('<u4').tobytes()).hexdigest(),
            'order_le_i64_sha256':hashlib.sha256(self.order.astype('<i8').tobytes()).hexdigest(),
            'initial_prefix_frequency_sha256':initial.identity['train_count_vector_sha256']}

    def batch_at(self, step):
        ix=self.order[(step-1)*self.batch:step*self.batch]*self.seq
        z=torch.as_tensor(self.ids[ix[:,None]+self.within],device='cuda');return z[:,:-1],z[:,1:]


def flat(grads):
    return torch.cat([g.reshape(-1) for g in grads])


def update(model,opt,target_params,extra,step,arm):
    model.train(); opt.zero_grad(set_to_none=True)
    x,y=extra.batch_at(step); groups=extra.bins[y].reshape(-1)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=model(x)
        losses=F.cross_entropy(logits.flatten(0,1).float(),y.reshape(-1),reduction='none')
        loss=losses.mean()
    del logits
    stats={}
    if arm=='projected':
        # Each subgroup contributes its share of the original global minibatch gradient.
        h=flat(torch.autograd.grad((losses*(groups==0)).mean(),target_params,retain_graph=True))
        t=flat(torch.autograd.grad((losses*(groups==1)).mean(),target_params,retain_graph=True))
        initial=flat([p.detach() for p in target_params]); hdott=torch.dot(h,t);t2=torch.dot(t,t)
        coefficient=torch.minimum(hdott,hdott.new_zeros(()))/t2.clamp_min(1e-24)
        correction=-coefficient*t
    loss.backward()
    if arm=='projected':
        g=flat([p.grad for p in target_params]);g_norm=g.norm()
        for p,delta in zip(target_params,correction.split([p.numel() for p in target_params])):
            p.grad.add_(delta.view_as(p))
        stats={'raw_head_tail_dot':float(hdott),'raw_head_tail_cosine':float(hdott/(h.norm()*t.norm()).clamp_min(1e-24)),
               'high_dot_tail_after':float(torch.dot(h+correction,t)), 'coefficient_added_to_tail':float(-coefficient),
               'correction_over_mixed_projection_grad_norm':float(correction.norm()/g_norm.clamp_min(1e-24)),
               'global_mix_dot_tail_before':float(torch.dot(g,t)), 'global_mix_dot_tail_after':float(torch.dot(g+correction,t))}
    gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    if arm=='projected':
        move=flat([p.detach() for p in target_params])-initial
        stats['actual_adamw_displacement_dot_batch_tail_grad']=float(torch.dot(move,t))
        stats['actual_adamw_displacement_norm']=float(move.norm())
    return dict(loss=float(loss.detach()),grad_norm=float(gn),lr=LR,counts=torch.bincount(groups,minlength=4).tolist(),**stats)


def write_checkpoint(path,model,opt,args,seed,arm,step,original,extra,validation,seconds):
    temp=path.with_suffix('.tmp.pt')
    state={'model':model.state_dict(),'optimizer':opt.state_dict(),'args':vars(args),'arm_condition':arm,
           'seed':seed,'step':512+step,'continuation_step':step,'tokens':(512+step)*args.batch*args.seq,
           'original_checkpoint_sha256':original,'data':extra.receipt,'train_seconds':seconds,'validation':validation,
           'torch_rng':torch.random.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
           'sampler':{'permutation_seed':83171+seed,'next_window_offset':step*args.batch,'train_order_sha256':extra.receipt['order_le_i64_sha256']}}
    torch.save(state,temp);os.replace(temp,path)


def run(root,base,manifest,arm,seed):
    out=root/'conflict_train'/f'{arm}_s{seed}';out.mkdir(exist_ok=True)
    if (out/'final.pt').is_file() and (out/'result.json').is_file():
        return read(out/'result.json')
    digest=manifest['initial'][str(seed)]['sha256']; original=Path(manifest['initial'][str(seed)]['path'])
    data=torch.load(original,map_location='cpu',weights_only=True,mmap=True)
    args=SimpleNamespace(**data['args']); assert args.arm=='pre_e4' and data['tokens']==1048576 and data['step']==512
    init=base.Windows(args); assert init.identity==data['data'];extra=ExtraWindows(args,init)
    model=base.LM(args).cuda(); opt=base.optimizer_for(model,args)
    previous=out/'latest.pt'; start=0; sec=0.; eval_seconds=0.;val=[];rows=[]
    state=data
    if previous.is_file():
        state=torch.load(previous,map_location='cpu',weights_only=True,mmap=True)
        assert state['original_checkpoint_sha256']==digest and state['data']==extra.receipt and state['arm_condition']==arm
        start=state['continuation_step'];sec=state['train_seconds'];val=state['validation'];eval_seconds=val[-1]['eval_seconds']
        rows=[json.loads(v) for v in (out/'history.jsonl').read_text().splitlines() if json.loads(v)['continuation_step']<=start]
        (out/'history.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rows))
    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
    initial_validation=data['validation'][-1]['metrics'];del data,state
    for pg in opt.param_groups:
        pg['lr']=LR
    names=[f'blocks.{i}.{part}.weight' for i in range(model.boundary,len(model.blocks)) for part in ('q_common','out')]
    ps=[dict(model.named_parameters())[name] for name in names]
    dev=torch.device('cuda'); tb=base.SummaryWriter(str(out/'tensorboard'));event_path=out/'history.jsonl'
    save(out/'config.json',dict(arm=arm,seed=seed,origin=digest,source_sha=manifest['source'],data=extra.receipt,
        original_args=vars(args),duration_steps=512,fixed_learning_rate=LR,affected_names=names,affected_numel=sum(p.numel() for p in ps),
        same_base_numerics='E06 BF16 autocast, FP32 AdamW moments/weights and CE, clip 1; loss mean over all 2048 predictions'))
    def evaluate(step):
        nonlocal eval_seconds
        torch.cuda.synchronize();before=time.perf_counter();met,_=base.evaluate(model,init,args,dev,args.eval_batches)
        torch.cuda.synchronize();duration=time.perf_counter()-before;eval_seconds+=duration
        evt=dict(event='eval',step=step+512,continuation_step=step,tokens=(step+512)*2048,added_tokens=step*2048,
                 metrics=met,train_seconds=sec,eval_seconds=eval_seconds)
        val.append(evt);base.add_row(event_path,evt)
        for g,v in met.items():
            tb.add_scalar('validation/'+g+'_nll',v['nll'],evt['tokens'])
        if step==0:
            save(out/'step0_parity.json',dict(max_absolute_delta_to_original=max(abs(met[g]['nll']-initial_validation[g]['nll']) for g in met),
                 original=initial_validation,local=met))
    if not start:
        if event_path.exists():
            event_path.write_text('')
        evaluate(0)
    wall_start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for step in range(start+1,STEPS+1):
        # Profile one genuine step of every arm. FLOPs coverage is documented in the operator record.
        profile=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) if step==2 else nullcontext()
        torch.cuda.synchronize();begin=time.perf_counter()
        with profile as prof:
            data=update(model,opt,ps,extra,step,arm)
        torch.cuda.synchronize();elapsed=time.perf_counter()-begin;sec+=elapsed
        if step==2:
            events={e.key:dict(calls=e.count,flops=int(e.flops)) for e in prof.key_averages() if e.flops is not None and e.flops>0}
            save(out/'step2_profile.json',dict(measured_step=2,operators=events,operator_flops=sum(v['flops'] for v in events.values()),
                matrix_flops=sum(v['flops'] for k,v in events.items() if k in ('aten::mm','aten::bmm','aten::addmm','aten::baddbmm')),
                note='PyTorch forward/backward host operator shape counts on one genuine update, 2 FLOPs per multiply-add. Fused SDPA, optimizer and some reductions are outside the matrix total.'))
        row=dict(event='train',step=step+512,continuation_step=step,tokens=(step+512)*2048,added_tokens=step*2048,
                 batch_tokens=2048,train_seconds=sec,step_seconds=elapsed,**data)
        base.add_row(event_path,row);rows.append(row);base.log_train(tb,row)
        if arm=='projected':
            tb.add_scalar('gradient/head_tail_cosine',row['raw_head_tail_cosine'],row['step'])
        if step%64==0:
            evaluate(step);tb.flush();write_checkpoint(out/('final.pt' if step==STEPS else 'latest.pt'),model,opt,args,seed,arm,step,digest,extra,val,sec)
    tb.close();train_rows=[r for r in rows if r['event']=='train'];assert len(train_rows)==STEPS
    profile=read(out/'step2_profile.json');r={'arm':arm,'seed':seed,'start_step':512,'end_step':1024,'new_updates':STEPS,
        'new_tokens':STEPS*2048,'tokens_including_prefix':2*STEPS*2048,'train_seconds':sec,'eval_seconds':eval_seconds,
        'train_seconds_excluding_profile_step':sum(v['step_seconds'] for v in train_rows if v['continuation_step']!=2),
        'measured_training_steps_excluding_profile':511,'wall_after_step0_this_process_s':time.perf_counter()-wall_start,
        'profile_matrix_flops_step2':profile['matrix_flops'],'operator_flops_step2':profile['operator_flops'],
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
        'final_checkpoint_sha256':sha(out/'final.pt'),'original_checkpoint_sha256':digest,'validation':val,
        'torch':str(torch.__version__),'cuda_version':torch.version.cuda,'device':torch.cuda.get_device_name(0),'completed_utc':utc()}
    if arm=='projected':
        get=lambda k:np.array([v[k] for v in train_rows]);r['correction']={
            'negative_head_tail_dot_steps':int((get('raw_head_tail_dot')<0).sum()),'n_steps':STEPS,
            'median_pre_cos':float(np.median(get('raw_head_tail_cosine'))),
            'median_correction_over_mixed_norm':float(np.median(get('correction_over_mixed_projection_grad_norm'))),
            'median_h_dot_t_after':float(np.median(get('high_dot_tail_after'))),
            'adamw_step_projects_onto_tail_descent_n':int((get('actual_adamw_displacement_dot_batch_tail_grad')<0).sum())}
    save(out/'result.json',r);print('COMPLETE',arm,seed,r['train_seconds'],val[-1]['metrics']['all']['nll'],val[-1]['metrics']['tail']['nll'],flush=True)
    del model,opt,ps;torch.cuda.empty_cache();return r


def summarize(out,results):
    rows=[]
    for seed in SEEDS:
        by={r['arm']:r for r in results if r['seed']==seed};plain,proj=by['adamw'],by['projected']
        base_end,test_end=[r['validation'][-1]['metrics'] for r in (plain,proj)]
        d=dict(seed=seed, endpoint_delta_nll={g:test_end[g]['nll']-base_end[g]['nll'] for g in base_end},
            adamw_endpoint={g:base_end[g]['nll'] for g in base_end}, projected_endpoint={g:test_end[g]['nll'] for g in test_end},
            train_wall_ratio_plain_over_projected=plain['train_seconds']/proj['train_seconds'],
            steady_time_ratio_plain_over_projected=plain['train_seconds_excluding_profile_step']/proj['train_seconds_excluding_profile_step'],
            matrix_ops_ratio_plain_over_projected=plain['profile_matrix_flops_step2']/proj['profile_matrix_flops_step2'], thresholds={})
        for end in (256,512):
            ref=next(v for v in plain['validation'] if v['continuation_step']==end)['metrics']
            rec={k:ref[k]['nll'] for k in ('tail','all')};rec['first_observed']={}
            for arm,res in by.items():
                hit=next((v for v in res['validation'] if all(v['metrics'][k]['nll']<=ref[k]['nll'] for k in ('tail','all'))),None)
                rec['first_observed'][arm]=None if hit is None else {k:hit[k] for k in ('continuation_step','added_tokens','tokens','train_seconds')}
            d['thresholds'][str(end)]=rec
        rows.append(d)
    save(out/'summary.json',dict(paired=rows,added_exposures_all_6=6*512*2048,unique_new_targets=512*2048,
        paired_seeds_meeting_both_endpoint_nll_improvements=sum(r['endpoint_delta_nll']['all']<0 and r['endpoint_delta_nll']['tail']<0 for r in rows),
        total_seeds=3,actual_runs=6,completed_utc=utc()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();r=a.root
    out=r/'conflict_train';out.mkdir(exist_ok=True);(out/'source').mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with (r/'local_mig.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if torch.cuda.device_count()!=1 or 'H100' not in torch.cuda.get_device_name(0):
            raise RuntimeError('Expected the single existing H100 MIG partition')
        if not (out/'strict.json').is_file() or not read(out/'strict.json').get('ok',True):
            raise RuntimeError('Missing strict input receipt')
        for fp in (Path(__file__).resolve(),r/'source/train.py'):
            dest=out/'source'/fp.name
            if dest.exists() and sha(dest)!=sha(fp):
                raise RuntimeError('Frozen continuation source differs from entrypoint')
            if not dest.exists():shutil.copy2(fp,dest)
        base=source(r);initial={}
        for seed in SEEDS:
            ck=r/'runs'/f'pre_e4_s{seed}'/'final.pt';orig=read(ck.parent/'result.json');assert orig['tokens']==1048576 and orig['code_sha256']==sha(r/'source/train.py')
            initial[str(seed)]={'path':str(ck),'sha256':sha(ck)}
        manifest={'source':{p.name:sha(p) for p in (out/'source').glob('*.py')},'initial':initial,'registered_utc':utc(),
            'hardware':torch.cuda.get_device_name(0),'device_total_gib':torch.cuda.get_device_properties(0).total_memory/2**30,
            'strict_receipt_sha256':sha(out/'strict.json'),'correction_dimensions':65536,'scope':'one paired round, three seeds',
            'evaluation_reference':'same-seed plain AdamW endpoints at +256 and +512 updates (both all and tail)',
            'scheduler':'fixed 0.00025 (original evaluation 512 endpoint rate); same seed starts from identical full AdamW/RNG states'}
        save(out/'preflight.json',manifest)
        results=[]
        for seed,order in [(17,('adamw','projected')),(29,('projected','adamw')),(43,('adamw','projected'))]:
            for arm in order:
                save(out/'current.json',dict(arm=arm,seed=seed,utc=utc(),pid=os.getpid()))
                results.append(run(r,base,manifest,arm,seed))
        summarize(out,results)


if __name__=='__main__':
    main()
