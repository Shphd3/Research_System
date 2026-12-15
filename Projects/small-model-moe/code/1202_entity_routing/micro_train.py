"""E03 paired single-H100 micro training, geometry and full-vocabulary evaluation."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'

import argparse
import copy
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data_panel import ROOT as DATA, filename, load_panel
from micro_model import ARMS, CONTROL_SOURCE, QO_ARMS, WIDTH, MicroDecoder
from micro_spectra import Spectra

ROOT=Path('/data/250010109/MoE_Router/experiments/1202_entity_routing')
OUT=ROOT/'results/micro'
LEGACY=Path(__file__).resolve().parent.parent/'1201_spectral_training'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk:=f.read(2**21):h.update(chunk)
    return h.hexdigest()

def write_json(path,doc):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def append_csv(path,rows,fields=None):
    if not rows:return
    columns=fields or list(rows[0])
    is_new=not path.exists() or path.stat().st_size==0
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns)
        if is_new:w.writeheader()
        w.writerows(rows)

def npz(path,**arrays):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)

def torchsave(path,data):
    tmp=path.with_suffix('.partial');torch.save(data,tmp);tmp.replace(path)

def order(seed,n,steps,batch):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n) for _ in range(math.ceil(steps*batch/n))])[:steps*batch].reshape(steps,batch)

def balanced_indices(panel,n_per_combo):
    combo=panel['combo_id'];return np.sort(np.concatenate([np.flatnonzero(combo==i)[:n_per_combo] for i in range(16)]))

def subset_train_eval(panel):
    return balanced_indices(panel,32)

def tensor(a,device):
    return torch.as_tensor(a,device=device,dtype=torch.long)

def batch(panel,ix,device):
    length=panel['lengths'][ix]
    return dict(ids=tensor(panel['input_ids'][ix,:int(length.max())],device),lens=tensor(length,device),
                family=tensor(panel['family_id'][ix],device),target=tensor(panel['answer_ids'][ix],device),
                labels=tensor(panel['labels'][ix],device),choices=tensor(panel['choices'][ix],device),
                evidence=tensor(panel['evidence_pos'][ix],device),row_id=tensor(ix,device))

def vectors(model,b):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return model.prefix(b['ids'],b['lens'])[1].float()

@torch.no_grad()
def learn_centers(frozen,panel,seed):
    n=len(panel['lengths'])
    ix=np.random.default_rng(seed+200731).choice(n,size=min(n,4096),replace=False)
    X=torch.cat([vectors(frozen,batch(panel,ix[i:i+64],'cuda')) for i in range(0,len(ix),64)])
    mu=X.mean(0);x=F.normalize(X-mu)
    rng=np.random.default_rng(seed+1133)
    centers=x[rng.choice(len(x),4,replace=False)].clone()
    for _ in range(40):
        scores=x@centers.T
        idx=scores.argmax(-1);dist=scores.max(1).values
        new=[]
        for j in range(4):
            subset=x[idx==j]
            new.append(F.normalize(subset.mean(0),dim=0) if len(subset) else x[dist.argmin()])
        updated=torch.stack(new)
        if (updated-centers).abs().max()<1e-6:break
        centers=updated
    return mu,centers,ix

@torch.no_grad()
def cluster_routes(frozen,model,panel,ix):
    result=[]
    for start in range(0,len(ix),64):
        v=vectors(frozen,batch(panel,ix[start:start+64],'cuda'))
        result.extend((F.normalize(v-model.cluster_mean)@model.centers.T).argmax(-1).cpu().numpy())
    return np.array(result,np.int8)

def duplicate_warm_leaf(model,optimizer):
    with torch.no_grad():
        for name,p in model.named_parameters():
            if 'leaf_' in name:
                p[1:].copy_(p[0:1].expand_as(p[1:]))
                for item in optimizer.state.get(p,{}).values():
                    if isinstance(item,torch.Tensor) and item.shape==p.shape:
                        item[1:].copy_(item[0:1].expand_as(item[1:]))

def loadmatched(values,rows,seed,split):
    # Keep the per-row random priority fixed across counterfactuals and distances.
    # Assignment can change only when the donor's histogram or cohort changes.
    salt=int.from_bytes(hashlib.sha256(f'{seed}/{split}'.encode()).digest()[:8],'little')
    ranks=np.asarray(rows,dtype=np.uint64)+np.uint64(salt)
    ranks=(ranks^(ranks>>30))*np.uint64(0xbf58476d1ce4e5b9)
    ranks=(ranks^(ranks>>27))*np.uint64(0x94d049bb133111eb)
    ranks^=ranks>>31
    result=np.empty(len(values),np.int64)
    result[np.argsort(ranks,kind='stable')]=np.sort(values)
    return result

def get_route_override(model,control,section,key,stage,idx,clusters,seed):
    if control is not None:
        if section=='train':v=control['train'][stage-1]
        elif section=='probe':v=control[key][stage]
        else:v=control['test'][key]
        return tensor(loadmatched(v,idx,seed,'test' if section=='test' else ('train' if key=='trainprobe' else key)), 'cuda')
    if model.arm=='G5cluster' and key in clusters:return tensor(clusters[key][idx],'cuda')
    return None

@torch.no_grad()
def predict(model,panel,ix,step,steps,all_ids,override=None,bs=96):
    model.eval();records={}
    for p in range(0,len(ix),bs):
        b=batch(panel,ix[p:p+bs],'cuda')
        r=None if override is None else override[p:p+bs]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            feat,route,_,_,_,_=model(b['ids'],b['lens'],b['family'],step,steps,override=r)
        logits=model.project(feat)
        four=logits.gather(1,b['choices']);sixteen=logits[:,all_ids]
        # Recompute four candidate rows independently from this exact same hidden state.
        direct=(model.embed.weight[b['choices']].float()*feat.float()[:,None]).sum(-1)
        norm=torch.logsumexp(logits,dim=-1)
        items=dict(scores_four=four,scores16=sixteen,pred=four.argmax(1),pred16=sixteen.argmax(1),
                   vocab_pred=logits.argmax(1),gold_logprob=logits.gather(1,b['target'][:,None])[:,0]-norm,
                   direct_maxerr=(direct-four).abs().max(1).values,direct_pred=direct.argmax(1),
                   route=route if model.arm not in ('G1','G2') else -torch.ones_like(route))
        for k,a in items.items():records.setdefault(k,[]).append(a.cpu().numpy())
    result={k:np.concatenate(v) for k,v in records.items()}
    result.update(row_id=np.asarray(ix),gold=panel['labels'][ix],answer_ids=panel['answer_ids'][ix],
                  choices=panel['choices'][ix],family=panel['family_id'][ix],
                  combo=panel['combo_id'][ix],freq=panel['frequency'][ix])
    return result

def route_purity(r,f):
    tab=np.zeros((4,4),int);np.add.at(tab,(f,r),1)
    return float(tab.max(axis=0).sum()/max(tab.sum(),1))

def scored_rows(result,scope,step,tokens,targets):
    rows=[]
    for key,f in [('all',None),('high',16),('rare',1)]:
        mask=np.ones(len(result['gold']),bool) if f is None else result['freq']==f
        y=result['gold'][mask];r=result['route'][mask];fams=result['family'][mask]
        rows.append(dict(step=step,prefix_tokens=tokens,prediction_tokens=targets,scope=scope,group=key,
                         n=len(y),correct=int((result['pred'][mask]==y).sum()),accuracy=float((result['pred'][mask]==y).mean()),
                         accuracy16=float((result['pred16'][mask]==4*fams+y).mean()),
                         full_accuracy=float((result['vocab_pred'][mask]==result['answer_ids'][mask]).mean()),
                         loss_full=float(-result['gold_logprob'][mask].mean()),purity=route_purity(r,fams) if np.all(r>=0) else None))
    return rows

def permuted_control(args,source):
    if source is None:return None
    path=OUT/f'{source}_{args.seed}'
    if not (path/'complete.json').is_file():raise RuntimeError(f'finish load donor {path} before running {args.arm}')
    with np.load(path/'route_schedule.npz') as d:
        control={'train':d['train'],'trainprobe':{},'val':{},'test':{}}
        for key in d.files:
            if key.startswith('trainprobe_') or key.startswith('val_'):
                section,u=key.rsplit('_',1);control[section][int(u)]=d[key]
    for variant in ('orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit'):
        for dist in (0,128,256):
            key=f'{variant}_{dist}'
            f=path/'predictions'/f'{key}.npz'
            if f.is_file():
                with np.load(f) as z:control['test'][key]=z['route']
    return control

def make_writer(path):
    try:
        sys.path.append('/data/250010109/dependency_packages/h768_tensorboard_analysis_220')
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(str(path),flush_secs=15)
    except (ModuleNotFoundError,ImportError) as e:
        print('TensorBoard import failed',str(e),flush=True);return None

def make_schedule(args):
    return {'arm':args.arm,'seed':args.seed,'steps':args.steps,'batch':args.batch,'base_lr':.0015,'lambda_orth':.01,
            'lambda_balance':.02,'vocab':151936,'d_model':256,'heads':4,'producer_layers':list(range(6)),
            'consumer_layers':list(range(6,10)),'ffn_dense':1024,'ffn_kv':1280,'ffn_expert':1248,
            'warmup_router_steps':200,'spectral_rank':16,'routing_anneal':'2.0 to 0.15 over first 80%; stochastic single leaf, selected weight to straight-through unit weight',
            'accuracy':'full FP32 tied LM projection in identical example batch then gather four candidates; unrestricted full and full16 audited separately',
            'token_coordinate':'unpadded prompt tokens prior to each update; one answer prediction per sample',
            'causality':'only decision token accesses route; all Producer caches computed independently of family and gate',
            'weight_decay':.01,'gradient_clip':1.0,'steps_per_full_curve':50}

def run(args):
    if not torch.cuda.is_available():raise RuntimeError('GPU required for formal run')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda');path=OUT/f'{args.arm}_{args.seed}' if not args.workdir else Path(args.workdir)
    path.mkdir(parents=True,exist_ok=True);(path/'predictions').mkdir(exist_ok=True);(path/'monitor').mkdir(exist_ok=True)
    if (path/'complete.json').is_file():
        d=json.loads((path/'complete.json').read_text())
        if d['steps']==args.steps and d['batch']==args.batch:return
        raise RuntimeError('Existing run has a different budget')
    spec=make_schedule(args);control=permuted_control(args,CONTROL_SOURCE.get(args.arm))
    train=load_panel('train');val=load_panel('val');n=len(train['lengths'])
    all_candidates=np.stack([train['choices'][np.flatnonzero(train['family_id']==f)[0]] for f in range(4)])
    assert len(np.unique(all_candidates))==16
    all_ids=tensor(all_candidates.reshape(-1),device)
    all_train=order(args.seed,n,args.steps,args.batch)
    tix=subset_train_eval(train);vix=np.arange(len(val['lengths']));fixed=balanced_indices(val,1)
    model=MicroDecoder(args.arm,args.seed).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=spec['base_lr'],betas=(.9,.98),weight_decay=.01,fused=True)
    gen=torch.Generator(device='cuda').manual_seed(args.seed+77)
    cfg={**spec,'capacity':model.capacity(),'hardware':torch.cuda.get_device_name(0),'pytorch':torch.__version__,
         'panel_sha256':{split:digest(DATA/filename(split)) for split in ('train','val')},
         'row_order_sha256':hashlib.sha256(all_train.tobytes()).hexdigest(),
         'code_sha256':{k:digest(Path(__file__).with_name(k)) for k in ['micro_model.py','micro_train.py','micro_spectra.py']},
         'fixed_validation_rows':fixed.tolist(),'actual_vocab_candidates':all_candidates.tolist()}
    write_json(path/'config.json',cfg)
    print('start',args.arm,args.seed,cfg['capacity'],cfg['hardware'],flush=True)
    spectra=Spectra();clusters={};frozen=None
    train_routes=np.zeros((args.steps,args.batch),dtype=np.int8);probe_routes={};prefix=0;start=1
    last_ck=path/'resume.pt'
    if last_ck.is_file():
        checkpoint=torch.load(last_ck,map_location='cpu',weights_only=False)
        if checkpoint['config']!=cfg:raise ValueError('config drift on resume')
        model.load_state_dict(checkpoint['model']);opt.load_state_dict(checkpoint['optimizer'])
        gen.set_state(checkpoint['generator']);start=checkpoint['step']+1;prefix=checkpoint['prefix']
        train_routes[:start-1]=checkpoint['routes'];probe_routes=checkpoint['probe_routes'];clusters=checkpoint['clusters']
        spectra.first=checkpoint['first'];spectra.previous=checkpoint['previous']
        # Truncate rows after the last atomically saved state. These steps will be replayed.
        for f in list((path/'monitor').glob('*.csv'))+[path/'updates.csv',path/'curves.csv']:
            if f.is_file():
                with f.open() as inp:rd=csv.DictReader(inp);cols=rd.fieldnames;kept=[v for v in rd if int(v['step'])<start]
                with f.open('w') as out:
                    w=csv.DictWriter(out,fieldnames=cols);w.writeheader();w.writerows(kept)
    writer=make_writer(path/'tensorboard'/f'from_{start}')
    if args.arm=='G5cluster' and start>200:
        frozen=copy.deepcopy(model).eval().requires_grad_(False)
        frozen.load_state_dict(torch.load(path/'cluster_encoder.pt',map_location='cpu',weights_only=True))
    def diagnostics(step):
        model.eval()
        for name,p,ix in [('trainprobe',train,tix),('val',val,vix)]:
            key='train' if name=='trainprobe' else 'val'
            if control is None:
                override=get_route_override(model,None,'probe',key,step,ix,clusters,args.seed)
            else:override=get_route_override(model,control,'probe',name,step,ix,clusters,args.seed)
            pred=predict(model,p,ix,step,args.steps,all_ids,override)
            probe_routes[f'{name}_{step}']=pred['route'].astype(np.int8)
            rows=scored_rows(pred,name,step,prefix,step*args.batch)
            append_csv(path/'curves.csv',rows)
            if writer:
                for row in rows:writer.add_scalar(f"{name}/accuracy_{row['group']}",row['accuracy'],step)
            if name=='val':
                npz(path/f'val_{step:04}.npz',row_id=ix,pred=pred['pred'].astype(np.int8),gold=pred['gold'].astype(np.int8),
                    route=pred['route'].astype(np.int8),freq=pred['freq'].astype(np.int8),family=pred['family'].astype(np.int8),
                    gold_logprob=pred['gold_logprob'])
                print('val',step,'high',round(rows[1]['accuracy'],4),'rare',round(rows[2]['accuracy'],4),'tokens',prefix,flush=True)
    def geometry(step):
        model.eval()
        if control is not None:
            # Fixed route for this separate geometry-only cohort. Exact counts come from
            # the donor if a validation checkpoint coincides, otherwise nearest earlier one.
            near=max(s for s in control['val'] if s<=step)
            over=tensor(loadmatched(control['val'][near][fixed],fixed,args.seed,'val'),device)
        else:over=get_route_override(model,None,'probe','val',step,fixed,clusters,args.seed)
        rows=spectra.record(model,batch(val,fixed,device),step,args.steps,over)
        for key,rs in rows.items():
            fields=None
            if key=='cache' and rs:fields=[k for k in rs[0] if k not in ['previous_step','cosine_previous','angle_previous','overlap8_previous','overlap8_initial']]+['previous_step','cosine_previous','angle_previous','overlap8_previous','overlap8_initial']
            append_csv(path/'monitor'/f'{key}.csv',rs,fields)
    if start==1:
        for f in [path/'updates.csv',path/'curves.csv',*(path/'monitor').glob('*.csv')]:
            if f.exists():f.unlink()
        diagnostics(0);geometry(0)
    for step in range(start,args.steps+1):
        model.train();ix=all_train[step-1];b=batch(train,ix,device)
        lr=spec['base_lr']*min(1,step/40)*(.15+.85*(1+math.cos(math.pi*max(0,step-40)/max(1,args.steps-40)))/2)
        for group in opt.param_groups:group['lr']=lr
        source_override=get_route_override(model,control,'train','train',step,ix,clusters,args.seed)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            feat,r,probs,_,_,_=model(b['ids'],b['lens'],b['family'],step,args.steps,override=source_override,generator=gen)
        lm=F.cross_entropy(model.project(feat),b['target'])
        ortho=model.overlap_loss(r) if args.arm in QO_ARMS else lm.new_zeros(())
        balance=4*(F.one_hot(r,4).float().mean(0).detach()*probs.mean(0)).sum() if args.arm=='G5gate' else lm.new_zeros(())
        lorth=.01 if args.arm in (QO_ARMS-{'G4free'}) else 0.
        lb=.02 if args.arm=='G5gate' else 0.
        loss=lm+lorth*ortho+lb*balance
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        prefix+=int(train['lengths'][ix].sum());pred_count=step*args.batch
        train_routes[step-1]=r.detach().cpu().numpy()
        update=dict(step=step,inputs=prefix,targets=pred_count,lm=float(lm),total=float(loss),
                    grad_norm=float(grad),lr=lr,orth_raw=float(ortho),orth_weighted=float(ortho)*lorth,
                    balance_raw=float(balance),balance_weighted=float(balance)*lb)
        append_csv(path/'updates.csv',[update])
        if writer:
            for tag,val_,at in [('tokens/train_lm_loss',update['lm'],pred_count),('updates/train_lm_loss',update['lm'],step),
                               ('tokens/train_total_loss',update['total'],pred_count),('updates/learning_rate',lr,step),
                               ('updates/grad_norm',update['grad_norm'],step),('progress/tokens_seen',prefix,step),
                               ('progress/effective_tokens_per_update',args.batch,step),('progress/optimizer_step',step,pred_count)]:
                writer.add_scalar(tag,val_,at)
            for key in ('orth','balance'):
                for typ in ('raw','weighted'):
                    writer.add_scalar(f'tokens/loss_component/{key}_{typ}',update[f'{key}_{typ}'],pred_count)
                    writer.add_scalar(f'updates/loss_component/{key}_{typ}',update[f'{key}_{typ}'],step)
        if step==200 and args.arm in ('G5cluster','G6cluster'):
            if args.arm=='G5cluster':
                frozen=copy.deepcopy(model).eval().requires_grad_(False)
                mu,cent,ix_fit=learn_centers(frozen,train,args.seed)
                model.cluster_mean.copy_(mu);model.centers.copy_(cent);model.centers_ready.fill_(True)
                torchsave(path/'cluster_encoder.pt',{k:v.detach().cpu() for k,v in frozen.state_dict().items()})
                for key,p in [('train',train),('val',val)]:
                    clusters[key]=cluster_routes(frozen,model,p,np.arange(len(p['lengths'])))
                npz(path/'cluster_fit.npz',training_rows=ix_fit,center=cent.cpu().numpy(),mean=mu.cpu().numpy(),
                    train_routes=clusters['train'],val_routes=clusters['val'])
            duplicate_warm_leaf(model,opt)
        if step%50==0 or step==args.steps:diagnostics(step)
        if step%50==0 or step in (75,525,575,625,675) or step==args.steps:geometry(step)
        if step%250==0 or step==args.steps:
            torchsave(last_ck,dict(model=model.state_dict(),optimizer=opt.state_dict(),generator=gen.get_state(),
                                  step=step,prefix=prefix,routes=train_routes[:step],probe_routes=probe_routes,
                                  first=spectra.first,previous=spectra.previous,clusters=clusters,config=cfg))
            if writer:writer.flush()
    npz(path/'route_schedule.npz',train=train_routes,**probe_routes)
    if writer:writer.flush();writer.close()
    torchsave(path/'model.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
    train_elapsed=time.time()
    all_results=[]
    for variant in ('orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit'):
        for dist in (0,128,256):
            fn=DATA/filename('test',variant,dist)
            if not fn.exists():
                if variant.startswith('matched_'):continue
                raise FileNotFoundError(fn)
            p=load_panel('test',variant,dist);ix=np.arange(len(p['lengths']));key=f'{variant}_{dist}'
            if frozen is not None:clusters[key]=cluster_routes(frozen,model,p,ix)
            over=get_route_override(model,control,'test',key,args.steps,ix,clusters,args.seed)
            pred=predict(model,p,ix,args.steps,args.steps,all_ids,over)
            npz(path/'predictions'/f'{key}.npz',**pred)
            all_results.extend(scored_rows(pred,key,args.steps,prefix,args.steps*args.batch))
    if (path/'test_summary.csv').exists():(path/'test_summary.csv').unlink()
    append_csv(path/'test_summary.csv',all_results)
    write_json(path/'complete.json',dict(arm=args.arm,seed=args.seed,steps=args.steps,batch=args.batch,
               prefix_tokens=prefix,prediction_tokens=args.steps*args.batch,checkpoint_sha256=digest(path/'model.pt'),
               evaluate_seconds=time.time()-train_elapsed,capacity=cfg['capacity'],controls=CONTROL_SOURCE.get(args.arm)))
    print('complete',path,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--batch',type=int,default=32);p.add_argument('--workdir',type=str)
    run(p.parse_args())
