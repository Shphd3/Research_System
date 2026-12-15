"""Four comparably initialized sparse Q/V banks; gate learns only from answer loss and balance."""
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from c_common import *
from c_prepare import warmup


def locked_method(panel):
    # All algorithms/masks are fitted without family labels. This one validation-stage choice uses them.
    reports=[json.loads((folder(panel,s)/'prepare.json').read_text()) for s in SEEDS]
    scores={k:float(np.mean([r['selectivity']['val_'+k]['mean'] for r in reports])) for k in ('c1','c2')}
    win=max(scores,key=scores.get)
    return win,scores


def selection(arm, panel, p, split, winner, seed, assignments):
    if arm=='oracle':return p['family'].astype(np.int64)
    sae=assignments[split+'_'+winner]
    if arm=='random':
        return random_routes(sae,p['freq'],seed+('train','val','test').index(split)+501)
    return sae


def extra_routes(arm,panel,seed,panels,features,order):
    if arm in ('c3','c3_random'):
        path=OUT/'natural_transfer'/'routes.npz'
        with np.load(path) as cfg:
            out={s:cfg[f'{s}_base_{seed}'] for s in panels}
        if arm=='c3_random':
            out={s:random_routes(routes,panels[s]['freq'],seed+501+j) for j,(s,routes) in enumerate(out.items())}
        return out
    if arm!='gate_random':raise ValueError(arm)
    prev=folder(panel,seed)/'gate8'
    if not (prev/'result.json').exists():raise RuntimeError('Finish learned gate before matching loads')
    # Preserve every observed TRAIN route count at each log knot. The longest interval is ten updates.
    latest=sorted({r['step']:r for r in (json.loads(s) for s in (prev/'train.jsonl').open())}.values(),key=lambda x:x['step'])
    rng=np.random.default_rng(seed+27931)
    last=0;counts=np.zeros(4,dtype=int);tr=np.full(len(order),-1,dtype=int)
    for point in latest:
        new=np.array(point['route_loads']);step=point['step']
        block=order[last*32:step*32];target=new-counts
        if min(target)<0 or target.sum()!=len(block):raise ValueError('Inconsistent recorded gate loads')
        tr[block]=rng.permutation(np.repeat(np.arange(4),target));counts=new;last=step
    assert (tr>=0).all() and last==500
    gate=Gate8().cuda().eval()
    gate.load_state_dict(torch.load(prev/'latest.pt',map_location='cpu',weights_only=False)['gate'])
    with torch.no_grad():
        vr=np.concatenate([gate(torch.tensor(x,device='cuda')).argmax(1).cpu().numpy() for x in np.array_split(features['val'],8)])
    te=np.load(prev/'test_fp32.npz')['route']
    return dict(train=tr,val=random_routes(vr,panels['val']['freq'],seed+503),test=random_routes(te,panels['test']['freq'],seed+504))

def forward(model,bank,gate,p,ix,route,features):
    ids,lens=prefix(p,ix,'cuda')
    if gate is None:
        groups=torch.as_tensor(route[ix],dtype=torch.long,device=ids.device)
        balance=torch.zeros((),device=ids.device)
        logits=model.logits(ids,lens,bank,groups)
    else:
        probs=gate(torch.as_tensor(features[ix],device=ids.device))
        groups=probs.argmax(1)
        confidence=probs.gather(1,groups[:,None])[:,0]
        # Exactly one selected expert on the forward pass. Straight-through confidence gradient on the backward pass.
        weight=1+confidence-confidence.detach()
        empirical=F.one_hot(groups,4).float().mean(0)
        balance=4*(empirical*probs.mean(0)).sum()
        logits=model.logits(ids,lens,bank,groups,weight)
    return logits,balance,groups


@torch.no_grad()
def evaluate(model,bank,gate,p,route,feat,limit=None):
    if limit:
        # Stable nested validation subset, fixed across arms and seeds.
        indices=np.random.default_rng(120214).permutation(len(p['labels']))[:limit]
    else:indices=np.arange(len(p['labels']))
    chunks=[];routes=[]
    choices=torch.tensor(p['choices'],device='cuda',dtype=torch.long)
    for begin in range(0,len(indices),64):
        ix=indices[begin:begin+64]
        logits,_,g=forward(model,bank,gate,p,ix,route,feat)
        y=torch.tensor(p['labels'][ix],device='cuda',dtype=torch.long)
        c=logits.index_select(1,choices)
        nll=F.cross_entropy(logits,y,reduction='none')
        chunks.append(torch.cat([c,nll[:,None],logits.argmax(-1)[:,None].float()],1).cpu().numpy())
        routes.append(g.cpu().numpy())
    values=np.vstack(chunks);groups=np.concatenate(routes)
    selected=p['choices'][values[:,:4].argmax(1)];gold=p['labels'][indices]
    rare=p['freq'][indices]==1
    metrics=dict(samples=len(indices),rare_n=int(rare.sum()),acc=float(np.mean(selected==gold)),
                 rare=float(np.mean(selected[rare]==gold[rare])),
                 nll=float(values[:,4].mean()),**hist(groups))
    cols=dict(base_id=p['base_id'][indices],combo=p['combo'][indices],freq=p['freq'][indices],family=p['family'][indices],
              labels=gold,choices=p['choices'],candidate_logits=values[:,:4],full_nll=values[:,4],
              vocab_top1=values[:,5].astype(np.int32),selected=selected,route=groups)
    return metrics,cols


def train(model,panel,seed,arm_request):
    path=folder(panel,seed)
    if not (path/'prepare.json').exists():raise RuntimeError('Training requires frozen warm and router assets')
    winner,scores=locked_method(panel)
    warmup(model,panel,seed,path)
    if hasattr(model,'restore_retrieval'):model.restore_retrieval()
    model.requires_grad_(False)
    panels={s:open_panel(DATA,s,False,panel=='endpoint') for s in ('train','val','test')}
    if hasattr(model,'render'):panels={s:model.render(p) for s,p in panels.items()}
    assignments=np.load(path/'routes.npz');features=np.load(path/'gate_inputs.npz')
    actual_feats={s:features[s] for s in panels}
    # Dataset-level scale uses features from the fitting 4096 TRAIN prefixes only.
    scale=max(float(np.sqrt(np.mean(actual_feats['train'][:4096].astype(np.float32)**2))),1e-8)
    actual_feats={s:(x.astype(np.float32)/scale).astype(np.float16) for s,x in actual_feats.items()}
    order=np.random.default_rng(seed+2701).permutation(len(panels['train']['labels']))
    arms=ARMS if arm_request=='all' else (arm_request,)
    for arm in arms:
        dst=path/arm;dst.mkdir(exist_ok=True)
        if (dst/'result.json').exists():continue
        bank=Bank('oracle',seed).cuda()
        gate=Gate8().cuda() if arm=='gate8' else None
        params=list(bank.parameters())+(list(gate.parameters()) if gate is not None else [])
        opt=torch.optim.AdamW(params,lr=3e-4,weight_decay=0)
        writer=SummaryWriter(str(dst/'tensorboard'))
        r=(extra_routes(arm,panel,seed,panels,actual_feats,order) if arm in ('c3','c3_random','gate_random') else
           {s:selection(arm,panel,p,s,winner,seed,assignments) for s,p in panels.items()})
        config=dict(seed=seed,panel=panel,arm=arm,winner=winner,validation_selectivity=scores,
                    gate_parameters=sum(x.numel() for x in gate.parameters()) if gate is not None else 0,
                    expert_parameters=sum(x.numel() for x in bank.parameters()),step_target=500,
                    same_max_active_experts=1,warm_sha256=sha(path/'warm.pt'),router_sha256=sha(path/'routers.pt'),
                    sae_sha256=sha(path/'sae.pt'),gate_input_scale=scale,
                    train_input_order_sha256=hashlib.sha256(order.tobytes()).hexdigest())
        atomic(dst/'config.json',config)
        counts=np.zeros(4,dtype=int);done=0;tokens=0;curve=[]
        if (dst/'latest.pt').exists():
            prev=torch.load(dst/'latest.pt',map_location='cuda',weights_only=False)
            if prev['config']!=config:raise ValueError('C resume configuration changed')
            bank.load_state_dict(prev['bank'])
            if gate is not None:gate.load_state_dict(prev['gate'])
            opt.load_state_dict(prev['opt']);done=prev['step'];curve=prev['curve'];tokens=prev['prefix_tokens'];counts=np.array(prev['counts'])
        def save(step):
            checkpoint(dst/'latest.pt',dict(bank=bank.state_dict(),gate=None if gate is None else gate.state_dict(),opt=opt.state_dict(),
                step=step,config=config,curve=curve,counts=counts.tolist(),prefix_tokens=tokens))
            atomic(dst/'curve.json',curve)
        def validation(step):
            met,_=evaluate(model,bank,gate,panels['val'],r['val'],actual_feats['val'],limit=512)
            curve.append(dict(step=step,prefix_tokens=tokens,prediction_tokens=step*32,**met))
            writer.add_scalar('validation/rare_accuracy',met['rare'],step*32)
            save(step)
        if not curve:validation(0)
        t0=time.monotonic();n0=tokens
        with (dst/'train.jsonl').open('a',buffering=1) as log:
            for step in range(done+1,501):
                ix=order[32*(step-1):32*step];p=panels['train']
                for pg in opt.param_groups:pg['lr']=3e-4*min(1.,step/25)
                opt.zero_grad(set_to_none=True)
                logits,balance,groups=forward(model,bank,gate,p,ix,r['train'],actual_feats['train'])
                labels=torch.tensor(p['labels'][ix],dtype=torch.long,device='cuda')
                lm=F.cross_entropy(logits,labels);loss=lm+.01*balance
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
                counts+=np.bincount(groups.detach().cpu().numpy(),minlength=4)
                tokens+=int(p['lengths'][ix].sum());pred=32*step
                for tag,val,n in [('tokens/train_lm_loss',lm,pred),('updates/train_lm_loss',lm,step),
                                  ('tokens/train_total_loss',loss,pred),('progress/tokens_seen',pred,step),
                                  ('progress/optimizer_step',step,step),('updates/learning_rate',opt.param_groups[0]['lr'],step)]:
                    writer.add_scalar(tag,float(val),n)
                if gate is not None:
                    for pref,n in [('tokens',pred),('updates',step)]:
                        writer.add_scalar(pref+'/loss_component/balance_raw',float(balance),n)
                        writer.add_scalar(pref+'/loss_component/balance_weighted',float(.01*balance),n)
                if step<4 or step%10==0:
                    report=dict(step=step,prefix_tokens=tokens,prediction_tokens=pred,lm_loss=float(lm),loss=float(loss),
                        grad_norm=float(norm),balance=float(balance),route_loads=counts.tolist(),
                        prefix_tokens_s=(tokens-n0)/(time.monotonic()-t0))
                    log.write(json.dumps(report)+'\n')
                if step%100==0:validation(step)
        final,cols=evaluate(model,bank,gate,panels['test'],r['test'],actual_feats['test'])
        np.savez_compressed(dst/'test_fp32.npz',**cols)
        atomic(dst/'result.json',dict(config=config,step=500,prediction_tokens=16000,prefix_tokens=tokens,
             train_loads=counts.tolist(),test=final,peak_cuda_bytes=torch.cuda.max_memory_allocated()))
        writer.close()
