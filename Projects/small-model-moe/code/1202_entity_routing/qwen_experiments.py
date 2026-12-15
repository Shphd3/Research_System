"""Paired transfer runs, same-batch full vocabulary verification and held-out Wikipedia."""
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from qwen_train import (DATA,HERE,OUT,LookupModel,SummaryWriter,arrays,base_config,candidate_ids,combine,
                        compressed,dense_outputs,digest,dump,event,load_panel,ordered,reset_events,row_accuracy,
                        take,tensor,torchsave,val_subset)
from qwen_experts import ARMS,Expert,final_readout,prepare_cache,run
from general_readout import SOURCE as WIKI,SHA as WIKI_SHA

BUDGET=400
LR=.0007
ORTH=.02
BAL=.02


def choices(probs,route):
    p=probs.gather(-1,route.unsqueeze(-1))
    return 1+(p-p.detach())


def pair_routes(labels,learned,permutation):
    return dict(shared=torch.zeros_like(learned),readout=labels,oracle=labels,gate=learned,
                random_oracle=labels[permutation],random_gate=learned[permutation])


def baseline(model,cache):
    with torch.no_grad():
        return run(model,cache,None,None,None)


def adapted(model,cache,base,e,r,g,st=None):
    if e.arm=="readout":
        return final_readout(cache.native,e,r,g).float()
    # Removing the unadapted re-evaluation's rounding difference guarantees
    # exact zero-step agreement with the original full-prefix BF16 forward.
    raw=run(model,cache,e,r,g,st)
    return cache.native.float()+(raw.float()-base.float())


def make_models(seed):
    return {a:Expert(a,seed).cuda() for a in ARMS}


def quota(expert):
    trained=sum(p.numel() for p in expert.parameters())
    expected=expert.active if expert.arm=="shared" else (147456*4 if expert.arm=="readout" else 73728*5)+8236
    if trained!=expected:raise AssertionError((expert.arm,expected,trained))
    return dict(stored_trainable=trained,per_item_task_active=expert.active,common_gate_gain=8236,
                common_half=73728 if expert.arm not in ("shared","readout") else 0,
                selected_leaf=73728 if expert.arm not in ("shared","readout") else (147456 if expert.arm=="readout" else 0))


@torch.inference_mode()
def eval_batch(model,experts,panel,idx,candidates,seed,batch=32):
    results={a:{} for a in (*ARMS,"course")}
    for off in range(0,len(idx),batch):
        ids=idx[off:off+batch];row=take(panel,ids)
        inp,position=arrays(row);cache=prepare_cache(model,inp,position);base=baseline(model,cache)
        policies={a:e.policy(cache.start) for a,e in experts.items()}
        # Identical label-free permutation of rows in paired variants, enough to
        # exactly match each batch's actual oracle or hard gate occupancies.
        perm=tensor(np.random.default_rng(61900+seed+off).permutation(len(ids)))
        lab=tensor(row["family_id"])[:,None]
        routes=pair_routes(lab,policies["gate"][2],perm)
        zero=dense_outputs(cache.native[:,0],model,row,candidates)
        zero["native_vs_manual_hidden_max"]=(cache.native.float()-base.float()).abs().amax((-1,-2)).cpu().numpy()
        zero["route"]=np.full(len(ids),-1,np.int16);combine(results["course"],zero)
        for a,e in experts.items():
            r=routes[a];g=policies[a][0];h=adapted(model,cache,base,e,r,g)
            obs=dense_outputs(h[:,0],model,row,candidates)
            obs["route"]=(r[:,0] if a!="shared" else torch.full_like(r[:,0],-1)).cpu().numpy().astype(np.int16)
            combine(results[a],obs)
    return {a:{k:np.concatenate(v) for k,v in values.items()} for a,values in results.items()}


def validation(model,experts,panel,idx,candidates,step,seed,seen,inputs,history,folder,name):
    preds=eval_batch(model,experts,panel,idx,candidates,seed)
    small=take(panel,idx)
    for a,rec in preds.items():
        summary=row_accuracy(rec,small)
        if a not in ('shared','course'):
            conf=np.zeros((4,4),np.int64);np.add.at(conf,(small['family_id'],rec['route']),1)
            summary['route_confusion']=conf.tolist()
        history.append(dict(arm=a,step=step,input_tokens=inputs,supervised_tokens=seen,**summary))
    dump(folder/(name+'.json'),history)
    print(json.dumps(dict(seed=seed,split=name,step=step,supervised=seen,rare4={x['arm']:x['rare_pred4'] for x in history if x['step']==step})),flush=True)


def fit(seed,batch,folder,model,experts):
    folder.mkdir(parents=True,exist_ok=True)
    train=load_panel('train');val=load_panel('val');ids16=candidate_ids(train)
    order=ordered(seed+91800,np.arange(len(train['labels'])),BUDGET*batch)
    course=OUT/('course_'+str(seed));file=folder/'resume.pt'
    cfg=base_config(seed,'paired_experts',batch,BUDGET,order,HERE/'qwen_experiments.py')
    cfg.update(course=str(course/'adapter.pt'),course_sha256=digest(course/'adapter.pt'),gate=json.loads((course/'result.json').read_text())['gate'],
        module_sha256=digest(HERE/'qwen_experts.py'),training_sha256=digest(HERE/'qwen_experiments.py'),
        arms={a:quota(m) for a,m in experts.items()},lr=LR,orth_lambda=ORTH,balance_lambda=BAL,
        root="full native Q/O plus shared rank2; shared rank4 in single branch",
        leaves="rank2 Q right / O left; independently re-read complete causal shared course prefix K/V on each of L12-17; selected answer-query tokens only",
        normalization="Each selected leaf and shared root get independent softmax. Equal average of native writes plus additive root/leaf O residuals",
        gate8="1024->8->4. During training hard categorical draw from annealed probabilities, straight-through selected probability for task gradient; all controls use same 8D network as bounded shared adapter gain.",
        numeric="last-query replay plus detached native-minus-replay baseline correction; final full-vocabulary FP32 scores, matched same-hidden reduced FP32 dot cross-check",
        negative_controls="within-batch independent permutation of contemporaneous oracle or learned leaf choices, deterministic row ordering and same random permutation for edits",
        orth_definition="mean over six unordered leaf pairs, Q-right/O-left spans and six layers of squared Frobenius overlap divided by rank two; off-example leaf spans participate only in regularization",
        trainable_note="task-active scalar count is matched per queried item; aggregate stored parameters and number of dense kernel calls differ by design")
    dump(folder/'config.json',cfg)
    if (folder/'fit.json').is_file():
        state=torch.load(file,map_location='cuda',weights_only=False)
        if state['step']!=BUDGET:raise ValueError("Unfinished expert checkpoint")
        for k,m in experts.items():m.load_state_dict(state['models'][k])
        return
    opts={a:torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=0.) for a,m in experts.items()}
    start=0;seen=0;inputs=0;hist=[];counts=np.zeros(4,np.int64)
    routing_names=('oracle','gate','random_oracle','random_gate')
    route_log={k:np.zeros((BUDGET,batch),np.int8) for k in routing_names}
    route_log['row_id']=np.zeros((BUDGET,batch),np.int32)
    if file.exists():
        st=torch.load(file,map_location='cuda',weights_only=False)
        for k in ('course_sha256','data_sha256','training_order_sha256','batch','steps'):
            if st['config'][k]!=cfg[k]:raise ValueError('Resume mismatch '+k)
        for a,m in experts.items():m.load_state_dict(st['models'][a]);opts[a].load_state_dict(st['opts'][a])
        start,inputs,seen,hist,counts=st['step'],st['input_tokens'],st['supervised'],st['history'],np.array(st['gate_counts'])
        if start:
            with np.load(folder/'training_routes.npz') as previous:
                for k,x in route_log.items():x[:start]=previous[k][:start]
    writers={}
    for name in ARMS:
        (folder/name).mkdir(exist_ok=True);reset_events(folder/name/'train.jsonl',start)
        writers[name]=SummaryWriter(str(folder/name/'tb'),filename_suffix='.from'+str(start))
    vix=val_subset(val,16);tix=val_subset(train,8)
    tlog=folder/'train_probe.json'
    train_hist=[r for r in json.loads(tlog.read_text()) if r['step']<=start] if tlog.exists() else []
    def checkpoint(step):
        validation(model,experts,val,vix,ids16,step,seed,seen,inputs,hist,folder,'validation')
        validation(model,experts,train,tix,ids16,step,seed,seen,inputs,train_hist,folder,'train_probe')
        for x in hist[-7:]:
            if x['arm']!='course':writers[x['arm']].add_scalar('valid/rare_accuracy',x['rare_pred4'],seen);writers[x['arm']].flush()
        compressed(folder/'training_routes.npz',step=np.arange(1,step+1),**{k:x[:step] for k,x in route_log.items()})
        torchsave(file,dict(step=step,input_tokens=inputs,supervised=seen,gate_counts=counts.tolist(),history=hist,config=cfg,
                          models={a:m.state_dict() for a,m in experts.items()},opts={a:o.state_dict() for a,o in opts.items()}))
    if not hist:checkpoint(0)
    t0=time.monotonic()
    try:
        for step in range(start+1,BUDGET+1):
            select=order[(step-1)*batch:step*batch];row=take(train,select)
            inp,pos=arrays(row);cache=prepare_cache(model,inp,pos);base=baseline(model,cache)
            gold=tensor(row['answer_ids']);lab=tensor(row['family_id'])[:,None]
            rng=np.random.default_rng(220031+seed*1000+step)
            noise=torch.tensor(rng.gumbel(size=(len(lab),1,4)),device=inp.device,dtype=torch.float32)
            tau=max(.15,2.*(.15/2.)**((step-1)/max(BUDGET-1,1)))
            with torch.no_grad():_,_,learned=experts['gate'].policy(cache.start,True,tau,noise)
            perm=tensor(rng.permutation(len(lab)));routes=pair_routes(lab,learned,perm)
            for name in routing_names:route_log[name][step-1]=routes[name].flatten().cpu().numpy()
            route_log['row_id'][step-1]=row['row_id']
            for name in ('oracle','gate'):
                actual=route_log[name][step-1];control=route_log['random_'+name][step-1]
                if not np.array_equal(np.bincount(actual,minlength=4),np.bincount(control,minlength=4)):
                    raise AssertionError('Unmatched routing load on step '+str(step))
            inputs+=int(row['lengths'].sum());seen+=len(lab);counts+=np.bincount(learned.flatten().cpu().numpy(),minlength=4)
            for name,m in experts.items():
                gain,probs,own=m.policy(cache.start,True,tau,noise if name=='gate' else None)
                route=routes[name]
                st=choices(probs,route) if name=='gate' else None
                h=adapted(model,cache,base,m,route,gain,st)
                logits=F.linear(h[:,0].float(),model.fp32_head);lm=F.cross_entropy(logits,gold);orth=m.orth()
                balance=lm.new_zeros(())
                if name=='gate':
                    load=F.one_hot(route,num_classes=4).float().mean((0,1))
                    balance=4*(load.detach()*probs.mean((0,1))).sum()
                loss=lm+ORTH*orth+BAL*balance
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite {name}')
                o=opts[name];o.zero_grad(set_to_none=True);loss.backward()
                grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True));o.step()
                event(folder/name/'train.jsonl',writers[name],dict(step=step,targets=seen,input_tokens=inputs,targets_this_step=len(lab),
                      loss=float(loss),lm=float(lm),orth=float(orth),balance=float(balance),grad=grad,lr=LR,tau=tau))
            if step%50==0:checkpoint(step)
        for a,m in experts.items():
            torchsave(folder/a/'model.pt',dict(arm=a,seed=seed,state=m.state_dict(),course_sha256=cfg['course_sha256'],step=BUDGET,config=quota(m)))
        dump(folder/'fit.json',dict(steps=BUDGET,seed=seed,supervised=seen,input_tokens=inputs,gate_counts=counts.tolist(),
                     checkpoint_sha256={a:digest(folder/a/'model.pt') for a in ARMS},elapsed_during_this_call=time.monotonic()-t0))
    finally:
        for w in writers.values():w.close()


def test(seed,batch,folder,model,experts):
    c=candidate_ids(load_panel('train')); rows=[]
    # Keep the same row permutation and load-matching groups across all lengths.
    evaluation_batch=max(16,batch//2)
    for d in (0,128,256):
        for v in ('orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit'):
            path=folder/(f'd{d}_{v}.npz')
            panel=load_panel('test',v,d);n=len(panel['labels'])
            if not path.exists():
                preds=eval_batch(model,experts,panel,np.arange(n),c,seed,evaluation_batch)
                allv={k:panel[k] for k in ('row_id','family_id','shell_id','frequency','combo_id','labels','answer_ids','u_ids','lengths','evidence_pos')}
                allv['candidate_ids']=c
                for arm,rec in preds.items():allv.update({arm+'__'+k:t for k,t in rec.items()})
                compressed(path,**allv)
            with np.load(path) as archive:
                for arm in (*ARMS,'course'):
                    records={k.split('__',1)[1]:archive[k] for k in archive.files if k.startswith(arm+'__')}
                    row=dict(arm=arm,seed=seed,distance=d,variant=v,n=n,**row_accuracy(records,panel),
                             fp32_mismatch=int(records['fp32_check_diff'].sum()),fp32_max_abs=float(records['fp32_max_abs'].max()))
                    rows.append(row)
            print('Qwen test',seed,d,v,n,flush=True)
    dump(folder/'testing.json',rows)


def wiki_panel():
    if digest(WIKI)!=WIKI_SHA:raise ValueError('Wikipedia source SHA changed')
    src=torch.load(WIKI,map_location='cpu',weights_only=False)['splits']['confirmation']
    _,cells=np.unique(np.column_stack([np.asarray(src['coarse']),np.asarray(src['fine'])]),axis=0,return_inverse=True)
    rng=np.random.default_rng(1201);idx=np.concatenate([rng.choice(np.flatnonzero(cells==j),8,replace=False) for j in np.unique(cells)])
    assert len(idx)==72 and len(np.unique(cells))==9
    return src['input_ids'][idx].long(),idx,cells[idx]


def wiki_nll(h,tgt,head):
    out=[]
    for i in range(0,h.shape[1],16):
        logits=F.linear(h[:,i:i+16].float(),head)
        out.append(F.cross_entropy(logits.transpose(1,2),tgt[:,i:i+16],reduction='none').cpu())
    return torch.cat(out,1).numpy()


@torch.inference_mode()
def wiki(seed,folder,model,experts):
    file=folder/'wikipedia.npz'
    if file.exists():return
    data,idx,cells=wiki_panel();store=defaultdict(list)
    counts=np.asarray(json.loads((folder/'fit.json').read_text())['gate_counts'],float);prior=counts/counts.sum()
    # Exact counterfactual load matching across held-out documents, at the same
    # prefix length. Keep an independent deployable synthetic-prior control too.
    gate_table=[]
    for off in range(0,len(data),4):
        toks=data[off:off+4].cuda();pos=torch.arange(63,255,device=toks.device)[None].expand(len(toks),-1)
        cache=prepare_cache(model,toks,pos)
        gate_table.append(experts['gate'].policy(cache.start)[2].cpu().numpy())
    gate_table=np.concatenate(gate_table)
    matched={}
    for offset,name in enumerate(('random_oracle','random_gate')):
        rng=np.random.default_rng(774001+seed+offset*1000)
        cycle=rng.permutation(len(data));perm=np.empty(len(data),int);perm[cycle]=np.roll(cycle,1)
        if np.any(perm==np.arange(len(data))):raise AssertionError('A control received its own document')
        matched[name]=gate_table[perm]
        if not np.array_equal(np.sort(gate_table,axis=0),np.sort(matched[name],axis=0)):
            raise AssertionError('Wikipedia routing load mismatch')
        store[name+'_route'].append(matched[name].astype(np.int8))
    for off in range(0,len(data),2):
        toks=data[off:off+2].cuda();pos=torch.arange(63,255,device=toks.device)[None].expand(len(toks),-1)
        tgt=toks[:,64:];cache=prepare_cache(model,toks,pos);unadapted=baseline(model,cache)
        policies={a:e.policy(cache.start) for a,e in experts.items()}
        gate=policies['gate'][2];rand=np.concatenate([np.random.default_rng(91000+seed+int(i)*100).random((1,192)) for i in idx[off:off+len(toks)]])
        # Oracle has no assigned Wikipedia family. Use the same trained gate as a
        # causal deployment proxy, and record every forced leaf separately.
        routes=dict(shared=gate*0,readout=gate,oracle=gate,gate=gate,
                    **{name:tensor(mat[off:off+len(toks)]) for name,mat in matched.items()})
        # In the rare event that a native BF16 kernel changes the gate decision
        # with batch size, keep the same cached, causal policy for all arms here.
        gate=tensor(gate_table[off:off+len(toks)])
        for name in ('readout','oracle','gate'):routes[name]=gate
        store['course'].append(wiki_nll(cache.native,tgt,model.fp32_head))
        for a in ARMS:
            h=adapted(model,cache,unadapted,experts[a],routes[a],policies[a][0])
            store[a].append(wiki_nll(h,tgt,model.fp32_head))
        for a,p in (('random_oracle',np.minimum((rand*4).astype(int),3)),('random_gate',np.searchsorted(prior.cumsum(),rand).clip(0,3))):
            h=adapted(model,cache,unadapted,experts[a],tensor(p),policies[a][0])
            store[a+'_prior_nll'].append(wiki_nll(h,tgt,model.fp32_head))
        for a in ('readout','oracle'):
            for leaf in range(4):
                constant=torch.full_like(gate,leaf)
                h=adapted(model,cache,unadapted,experts[a],constant,policies[a][0])
                store[a+'_forced'+str(leaf)].append(wiki_nll(h,tgt,model.fp32_head))
        store['gate_route'].append(gate.cpu().numpy().astype(np.int8))
    # Original checkpoint, identical 72 documents and scored positions. Removing
    # only the separately stored course adapters restores the original weights.
    raw=model.updates; model.updates=torch.nn.ModuleDict()
    try:
        for off in range(0,len(data),4):
            toks=data[off:off+4].cuda();pos=torch.arange(63,255,device=toks.device)[None].expand(len(toks),-1)
            cache=prepare_cache(model,toks,pos);store['frozen_native'].append(wiki_nll(cache.native,toks[:,64:],model.fp32_head))
    finally:model.updates=raw
    obs={k:np.concatenate(v) for k,v in store.items()}
    assert all(v.shape==(72,192) for v in obs.values())
    compressed(file,**obs,wiki_row=idx,wiki_domain=cells)


def execute(a):
    folder=OUT/('experts_'+str(a.seed));folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').is_file():return
    src=OUT/('course_'+str(a.seed))/'adapter.pt'
    m=LookupModel.from_checkpoint(src);experts=make_models(a.seed)
    if a.stage=='experts':
        fit(a.seed,a.batch,folder,m,experts)
    else:
        for name,e in experts.items():e.load_state_dict(torch.load(folder/name/'model.pt',map_location='cuda',weights_only=False)['state'])
    if a.stage in ('experts','evaluate'):test(a.seed,a.batch,folder,m,experts)
    if a.stage in ('experts','wiki'):wiki(a.seed,folder,m,experts)
    if (folder/'testing.json').is_file() and (folder/'wikipedia.npz').is_file():
        dump(folder/'result.json',dict(seed=a.seed,checkpoint_sha256=digest(src),tested=15,wiki_targets=13824,
            completed_arms=list(ARMS),course_gate=json.loads((src.parent/'result.json').read_text())['gate']))
