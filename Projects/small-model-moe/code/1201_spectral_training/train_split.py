"""One matched single-GPU run for L13 Qwen attention adaptation."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from split_model import SplitModel, MODEL

ROOT=Path('/data/250010109/MoE_Router/experiments/1201_spectral_training')


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as file:
        for block in iter(lambda:file.read(2**20),b''): h.update(block)
    return h.hexdigest()


def dump(path, data):
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def append(path, data):
    with path.open('a') as file:
        file.write(json.dumps(data,allow_nan=False)+'\n')


class Panel:
    def __init__(self,path):
        self.path=Path(path)
        with np.load(path) as arr:self.d={k:arr[k] for k in arr.files}
        self.choices=self.d['choices']
    def batch(self,ix,device):
        return tuple(torch.as_tensor(self.d[k][ix],device=device,dtype=torch.long) for k in ('input_ids','lengths','labels'))
    def __len__(self):return len(self.d['labels'])


def eval_ids(panel,limit):
    if not limit or limit>=len(panel):return np.arange(len(panel))
    # Stratify a capped pilot on the sixteen fixed compositions; index order shared across edits.
    groups=[np.flatnonzero(panel.d['combo']==c) for c in range(16)]
    rows=[groups[i%16][i//16] for i in range(limit)]
    return np.sort(rows)


@torch.inference_mode()
def evaluate(model,panel,device,batch,limit=0,store=None,indices=None):
    ix=eval_ids(panel,limit) if indices is None else indices
    choices=torch.tensor(panel.choices,device=device)
    losses=[];cand=[];full=[];input_n=0
    for start in range(0,len(ix),batch):
        ids,lens,y=panel.batch(ix[start:start+batch],device)
        logits=model.logits(ids,lens)
        losses.append(F.cross_entropy(logits,y,reduction='none').cpu().numpy())
        cand.append(logits[:,choices].cpu().numpy());full.append(logits.argmax(-1).cpu().numpy())
        input_n+=int(lens.sum())
    cand=np.concatenate(cand);full=np.concatenate(full);nll=np.concatenate(losses)
    preds=panel.choices[cand.argmax(1)];y=panel.d['labels'][ix];ok=preds==y
    combo=panel.d['combo'][ix];freq=panel.d['freq'][ix];family=panel.d['family'][ix]
    ordered=np.sort(cand,axis=1); margin=ordered[:,-1]-ordered[:,-2]
    def stats(mask):
        return {'n':int(mask.sum()),'acc':float(ok[mask].mean()),'nll':float(nll[mask].mean()),
                'full_acc':float((full[mask]==y[mask]).mean())}
    result=dict(overall=stats(np.ones(len(ix),dtype=bool)),inputs=input_n,
                by_combo={str(c):stats(combo==c) for c in np.unique(combo)},
                by_freq={str(f):stats(freq==f) for f in np.unique(freq)},
                by_family={str(f):stats(family==f) for f in np.unique(family)})
    for key,f in [('rare',1),('high',16)]:
        groups=[ok[combo==c].mean() for c in np.unique(combo[freq==f])]
        if groups:result[key]=dict(result['by_freq'][str(f)],acc=float(np.mean(groups)))
    if store:
        np.savez_compressed(store,base_id=panel.d['base_id'][ix],combo=combo,freq=freq,family=family,
            distance=panel.d['distance'][ix],evidence_pos=panel.d['evidence_pos'][ix],
            choices=panel.choices,labels=y,candidate_logits=cand,candidate_pred=preds,full_pred=full,
            answer_nll=nll,margin=margin)
    return result


def counterfactuals(out):
    with np.load(out/'test_predictions.npz') as orig, np.load(out/'test_flip_predictions.npz') as flip, np.load(out/'test_ctrl_predictions.npz') as ctrl:
        if not np.array_equal(orig['base_id'],flip['base_id']) or not np.array_equal(orig['base_id'],ctrl['base_id']):
            raise ValueError('Counterfactual rows must match on base ID')
        if np.any(orig['labels']==flip['labels']) or np.any(orig['labels']!=ctrl['labels']):
            raise ValueError('Counterfactual gold mismatch')
        o=orig['candidate_pred'];f=flip['candidate_pred'];c=ctrl['candidate_pred']; gold=orig['labels']
        return dict(n=len(o),original_and_flipped_both_correct=float(((o==gold)&(f==flip['labels'])).mean()),
            flip_prediction_changed=float((f!=o).mean()),irrelevant_prediction_unchanged=float((c==o).mean()),
            original_and_irrelevant_both_correct=float(((o==gold)&(c==gold)).mean()))


def make_order(n,batch,steps,seed,overfit):
    rng=np.random.default_rng(seed);order=rng.permutation(n)
    if overfit:
        pool=order[:overfit]
        return np.concatenate([rng.permutation(pool) for _ in range((batch*steps+overfit-1)//overfit)])[:batch*steps],pool
    if steps*batch>n:raise ValueError('Single pass budget exceeded')
    return order[:steps*batch],None


def run(args):
    device=args.device;out=args.out;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    if args.verify:
        from check_split import check
        return check(out,args.data,device)
    tb_runtime=Path("/data/250010109/dependency_packages/h768_tensorboard_analysis_220")
    if tb_runtime.is_dir():sys.path.insert(0,str(tb_runtime))
    from torch.utils.tensorboard import SummaryWriter
    if args.batch%args.microbatch:raise ValueError('microbatch must divide batch')
    suffix='' if args.task=='main' else '_'+args.task
    train=Panel(args.data/('train'+suffix+'.npz'))
    val=Panel(args.data/('val'+suffix+'.npz'))
    order,overfit_pool=make_order(len(train),args.batch,args.steps,args.seed,args.overfit)
    dtype=torch.float32 if args.fp32 else torch.bfloat16
    model=SplitModel(args.arm,args.seed,dtype,device)
    params=list(p for p in model.parameters() if p.requires_grad)
    if sum(p.numel() for p in params)!=147456:raise ValueError('Wrong count of trainable parameters')
    cfg=dict(arm=args.arm,seed=args.seed,task=args.task,steps=args.steps,batch=args.batch,microbatch=args.microbatch,
        eval_limit=args.eval_limit,lr=args.lr,overfit=args.overfit,model=str(MODEL),dtype=str(dtype),trainable=147456,
        layer_index=13,split_rank=8,adapter_rank=4,svd_rank_threshold='smax*eps32*max(shape)',warmup=25,
        optimizer='AdamW(.9,.999), zero weight decay, global grad clip 1',valid_targets_per_sample=1,
        objective='Full vocabulary natural-log CE on one answer token per example',auxiliary_losses=[],
        input_order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),panel_sha256=digest(train.path),
        validation_sha256=digest(val.path),model_config_sha256=digest(MODEL/'config.json'),
        model_code_sha256=digest(Path(__file__).parent/'split_model.py'),trainer_sha256=digest(__file__),
        gpu=torch.cuda.get_device_name() if device.startswith('cuda') else device,device=device,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),torch_version=torch.__version__,cost_dtype=str(dtype))
    key={k:v for k,v in cfg.items() if k not in ('gpu','device','cuda_visible_devices','torch_version','trainer_sha256')}
    if (out/'config.json').exists():
        old=json.loads((out/'config.json').read_text())
        if any(old.get(k)!=v for k,v in key.items()):raise ValueError('Existing run config incompatible')
    dump(out/'config.json',cfg);dump(out/'spectral_indices.json',model.attn.rank_audit)
    optim=torch.optim.AdamW(params,lr=args.lr,weight_decay=0)
    initial=0; tokens=0; rares=0; elapsed=0.;hist=[];counts=np.zeros(16,dtype=np.int64)
    cp=out/'latest.pt'
    if cp.exists():
        state=torch.load(cp,map_location=device,weights_only=False)
        if state['key']!=key:raise ValueError('Resume configuration mismatch')
        model.load_adapter(state['adapters']);optim.load_state_dict(state['optimizer'])
        initial=state['step'];tokens=state['input_tokens'];rares=state['rare_examples'];elapsed=state['train_s']
        hist=state['validation'];counts=np.asarray(state['combo_counts'])
    # A crash can leave several updates logged after the most recent durable checkpoint.
    # Trim those rows for replay. The segment manifest identifies the valid interval of
    # each event file on both optimizer and supervised-token axes.
    log=out/'train.jsonl'
    if log.exists():
        with log.open() as file:valid=[json.loads(line) for line in file if line.endswith('\n')]
        temp=out/'train.resume'
        with temp.open('w') as file:
            for row in valid:
                if row['step']<=initial:file.write(json.dumps(row)+'\n')
        os.replace(temp,log)
    segments_path=out/'tensorboard_segments.json'
    segments=json.loads(segments_path.read_text()) if segments_path.exists() else []
    if segments:
        segments[-1]['end_step']=initial
        segments[-1]['end_supervised']=initial*args.batch
    suffix_id=f'.segment_{len(segments):03d}_from_{initial}'
    segments.append(dict(suffix=suffix_id,start_step_exclusive=initial,start_supervised_exclusive=initial*args.batch))
    dump(segments_path,segments)
    tb=SummaryWriter(str(out/'tensorboard'),filename_suffix=suffix_id)
    def ckpt(step):
        state=dict(adapters=model.adapter_state(),optimizer=optim.state_dict(),key=key,step=step,input_tokens=tokens,
                   rare_examples=rares,train_s=elapsed,validation=hist,combo_counts=counts.tolist())
        tmp=out/'latest.pending';torch.save(state,tmp);os.replace(tmp,cp)
        p=out/f'ckpt_{step:06d}.pt'
        # Immutable evaluation checkpoints store model updates only; latest additionally owns resumable optimizer state.
        if not p.exists():
            torch.save(dict(adapters=state['adapters'],step=step,seed=args.seed,arm=args.arm,input_tokens=tokens),tmp);os.replace(tmp,p)
    def validate(step):
        values=evaluate(model,val,device,args.eval_batch,args.eval_limit)
        row=dict(step=step,supervised=step*args.batch,input_tokens=tokens,rare_examples=rares,
                 combo_counts=counts.tolist(),train_s=elapsed,**values)
        if overfit_pool is not None:
            row['overfit_train']=evaluate(model,train,device,args.eval_batch,indices=overfit_pool)
        hist.append(row);dump(out/'validation.json',hist)
        for k in ('rare','high','overall'):
            if k in row:tb.add_scalar('validation/'+k+'_accuracy',row[k]['acc'],step)
        tb.flush();ckpt(step)
        print(json.dumps(dict(step=step,arm=args.arm,seed=args.seed,input_tokens=tokens,rare_acc=row['rare']['acc'],high_acc=row['high']['acc'],avg_nll=row['overall']['nll'])),flush=True)
    if not hist:
        with torch.inference_mode():
            ids,lens,_=val.batch(np.arange(min(32,len(val))),device)
            parts=model.features(ids,lens)
            dump(out/'init_writes.json',{k:dict(mean_l2=float(v.float().norm(dim=-1).mean()),
                rms=float(v.float().square().mean().sqrt())) for k,v in parts.items() if k in ('head_write','tail_write') and v is not None})
        validate(0)
    try:
        for i in range(initial,args.steps):
            start=time.monotonic();ix=order[i*args.batch:(i+1)*args.batch]
            optim.zero_grad(set_to_none=True);lr=args.lr*min(1.,(i+1)/25)
            for pg in optim.param_groups:pg['lr']=lr
            loss_sum=0.;window_tokens=0
            for a in range(0,args.batch,args.microbatch):
                ids,lens,y=train.batch(ix[a:a+args.microbatch],device)
                logits=model.logits(ids,lens)
                loss=F.cross_entropy(logits,y,reduction='sum')/len(ix)
                loss.backward();loss_sum+=float(loss.detach());window_tokens+=int(lens.sum())
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));optim.step()
            if not np.isfinite(loss_sum):raise ValueError('nonfinite loss')
            if device.startswith('cuda'):torch.cuda.synchronize()
            elapsed+=time.monotonic()-start;tokens+=window_tokens;rares+=int((train.d['freq'][ix]==1).sum())
            counts+=np.bincount(train.d['combo'][ix],minlength=16)
            step=i+1;target_count=step*args.batch
            append(out/'train.jsonl',dict(step=step,supervised=target_count,input_tokens=tokens,rare_examples=rares,
                loss=loss_sum,grad_norm=norm,lr=lr,train_s=elapsed,input_tokens_per_s=tokens/elapsed))
            for k,v,s in [('tokens/train_lm_loss',loss_sum,target_count),('updates/train_lm_loss',loss_sum,step),
                ('tokens/train_total_loss',loss_sum,target_count),('updates/learning_rate',lr,step),
                ('progress/tokens_seen',target_count,step),('progress/optimizer_step',step,target_count),
                ('progress/effective_tokens_per_update',args.batch,step),('progress/nonpadding_input_tokens',tokens,step)]:
                tb.add_scalar(k,v,s)
            if step%args.interval==0 or step==args.steps:validate(step)
    finally:tb.close()
    tests={}
    test_splits=['test'+suffix]
    if args.task=='main' and not args.skip_edits:test_splits+=['test_flip','test_ctrl','test_long']
    for k in test_splits:
        tp=Panel(args.data/(k+'.npz'))
        tests[k]=evaluate(model,tp,device,args.eval_batch,args.eval_limit,store=out/(k+'_predictions.npz'))
    threshold=next((r for r,s in zip(hist,hist[1:]) if r['rare']['acc']>=.7 and s['rare']['acc']>=.7),None)
    final=dict(step=args.steps,input_tokens=tokens,supervised=args.steps*args.batch,rare_examples=rares,combo_counts=counts.tolist(),
        training_s=elapsed,input_tokens_per_s=tokens/elapsed if elapsed else None,
        peak_gpu_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,
        threshold={k:threshold[k] for k in ('step','input_tokens','supervised','rare_examples','train_s')} if threshold else None,
        test=tests)
    if 'test_flip' in tests:final['paired']=counterfactuals(out)
    dump(out/'result.json',final)


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=list('ABCD'),default='A');p.add_argument('--seed',type=int,default=17)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--device',default='cuda');p.add_argument('--steps',type=int,default=500)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--microbatch',type=int,default=32)
    p.add_argument('--eval-batch',type=int,default=64);p.add_argument('--interval',type=int,default=50)
    p.add_argument('--eval-limit',type=int,default=0);p.add_argument('--task',choices=('main','oracle','end','hint'),default='main')
    p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--overfit',type=int,default=0)
    p.add_argument('--skip-edits',action='store_true');p.add_argument('--verify',action='store_true')
    p.add_argument('--fp32',action='store_true');p.add_argument('--threads',type=int,default=2)
    return p


if __name__=='__main__':run(cli().parse_args())
