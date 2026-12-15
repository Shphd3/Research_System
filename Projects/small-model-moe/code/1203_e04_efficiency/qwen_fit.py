"""Six paired sparse adapter arms, deterministic content router, and base-model retention."""
import time
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from qwen_common import *
from qwen_measure import bank,put_state,write_conditions,wiki_measure,cache_at
from qwen_auto import formal_panel

BATCH=32; REPLAY=12; LR=.00048; WIKI_CE=.15; INITIAL_KL=8.; ORTH=.02
RATES=(.001,.003,.009,.0003,.018)


@torch.no_grad()
def routing_inputs(model,p,ix):
    out=[]
    for off in range(0,len(ix),32):
        row=take(p,ix[off:off+32]);x,pos=arrays(row)
        h=model.embed(x);rope=model.rope(x)
        for lay in model.layers[:12]:h=lay.finish(h,lay.attn(rms(h,lay.pre),rope))
        raw_pos=tensor(row['raw_lengths']-1) if 'raw_lengths' in row else pos[:,0]
        out.append(h[torch.arange(len(h),device=x.device),raw_pos])
    return torch.cat(out)[:,None]


@torch.no_grad()
def calibrate_rate(gate,fit_x,other,stats,bias,initial=True):
    pp=gate_policy(gate,fit_x,stats)[1].reshape(-1,4)
    vv=gate_policy(gate,other,stats)[1].reshape(-1,4)
    rng=np.random.default_rng(99174)
    sequence=np.concatenate([rng.permutation(len(pp)) for _ in range(8)])[:32*120]
    proposals=[]
    for rate in RATES:
        b=bias.clone()
        for off in range(0,len(sequence),32):
            z=(pp[sequence[off:off+32]]+b).topk(1).indices
            b=next_bias(b,torch.bincount(z.flatten(),minlength=4),rate)
        route=(vv+b).topk(1).indices
        proposals.append((rate,ent(cpu(route)),b))
    eligible=[i for i,x in enumerate(proposals) if x[1]>1.75]
    ix=eligible[0] if eligible else int(np.argmax([x[1] for x in proposals]))
    rr,ee,bb=proposals[ix]
    return rr,bb if initial else bias,dict(selected=rr,expected_label_free_entropy=ee,choices=[dict(rate=r,entropy=e) for r,e,_ in proposals])


def stream(seed,train,docs):
    n=600*BATCH;m=600*REPLAY
    return ordered(seed+91800,np.arange(len(train['labels'])),n),ordered(seed+41209,np.arange(len(docs)),m),np.random.default_rng(seed+95211).integers(63,255,m)


def batch_inputs(row,wd,wi,wp):
    n=len(row['labels']);lens=np.concatenate([row['lengths'],wp+1]).astype(int)
    allx=np.zeros((len(lens),int(lens.max())),np.int64)
    for j,l in enumerate(lens[:n]):allx[j,:l]=row['input_ids'][j,:l]
    for j,l in enumerate(lens[n:]):allx[n+j,:l]=wd[wi[j],:l]
    return tensor(allx),tensor(lens[:,None]-1),tensor(wd[wi,wp+1]),int(lens[n:].sum())


def make_order(seed,step,n,w):
    rg=np.random.default_rng(seed+77317*step)
    return tensor(np.r_[rg.permutation(n),n+rg.permutation(w)])


def fit(seed):
    folder=OUT/f'fit_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return
    cp,course=qualified(seed)
    if not course['gate']:raise RuntimeError('The independent rare-pair course gate has not passed; run its predefined repair first')
    m=LookupModel.from_checkpoint(cp)
    train=formal_panel(m,seed,'train');cal=formal_panel(m,seed,'calibration');classes=candidates(train)
    docs,_=langs('train');order,worder,wpos=stream(seed,train,docs);models=bank(seed)
    idx=np.sort(np.concatenate([np.flatnonzero((train['combo_id']==c)&np.isin(train['frequency'],[16,8]))[:128] for c in range(16)]))
    fit_x=routing_inputs(m,train,idx);other=routing_inputs(m,cal,np.arange(len(cal['labels'])))
    norm=F.layer_norm(fit_x.float(),(fit_x.shape[-1],))
    stats={'mean':norm.mean((0,1)),'invstd':norm.flatten(0,1).std(0).clamp_min(.018).reciprocal()}
    bias=torch.zeros(4,device='cuda');rate,bias,diagnostic=calibrate_rate(models['gate'],fit_x,other,stats,bias)
    compressed(folder/'gate_fit_refs.npz',train_row=train['row_id'][idx],mean=cpu(stats['mean']),invstd=cpu(stats['invstd']))
    cfg=prepare_qkv_config(seed,'six_arms');cfg.update(course=str(cp),course_sha=digest(cp),course_gate=course['gate'],initial_bias_and_rate=diagnostic,
        batch=BATCH,replay=REPLAY,step=600,marks=STEPS,order_sha=sha_array(order),wiki_order_sha=sha_array(worder),wiki_pos_sha=sha_array(wpos),
        gate_unlabeled_frequent_reference_rows=len(idx),gate_unlabeled_frequent_reference_prefix_tokens=int(train['lengths'][idx].sum()),
        gate_unlabeled_calibration_rows=len(cal['labels']),gate_unlabeled_calibration_prefix_tokens=int(cal['lengths'].sum()),
        active={a:quota(e)['per_item_task_active'] for a,e in models.items()},lr=LR,orth=ORTH,initial_kl=INITIAL_KL,wiki_ce=WIKI_CE,
        input_features='per-token layer normalization then train frequent-only feature centering/scaling, shared by all arm-sized gain networks',
        hard_route='training and deployment identical top1(P+load_bias); selected unit-weight output STE through selected unbiased P; post-update online bias counts all 32 task+12 replay query routes; no sampling or balance auxiliary',
        wiki='teacher original pretrained checkpoint, one held-out-from-confirmation train Wiki position/document; oracle uses same learned online gate proxy; random counts matched separately for task and Wiki',
        dev_adaptation='each registered step uses all 288 independent Wiki dev windows x 192 targets (55,296); if worst dev Wiki delta>.043 increase common KL to max32; only separate calibration questions can adjust router bias')
    dump(folder/'config.json',cfg);torchsave(folder/'normalizer.pt',stats)
    compressed(folder/'data_order.npz',entity=order,language=worder,language_prediction_position=wpos)
    opts={a:torch.optim.AdamW(e.parameters(),lr=LR,weight_decay=0.) for a,e in models.items()}
    rnd_names=('oracle','gate','random_oracle','random_gate')
    route_hist={a:np.zeros((600,BATCH+REPLAY),np.int8) for a in rnd_names}
    probability_history=np.zeros((600,BATCH+REPLAY,4),np.float32);bias_history=np.zeros((600,4),np.float32)
    trainids=train['row_id'][order].reshape(600,BATCH)
    start=0;ei=wi=et=wt=rawrare=0;unique=set();unique_worlds=set();wkl=INITIAL_KL;descriptors=[]
    resume=folder/'resume.pt';events=folder/'events.jsonl'
    if resume.exists():
        s=torch.load(resume,map_location='cuda',weights_only=False);put_state(models,s)
        for a in models:opts[a].load_state_dict(s['opts'][a])
        start=s['step'];ei,wi,et,wt,rawrare,unique=s['counts'];unique=set(unique);bias=s['bias'];rate=s['rate'];wkl=s['wkl'];descriptors=s['descriptors']
        if 'world_id' in train:
            used=order[:start*BATCH];unique_worlds.update(train['world_id'][used][train['frequency'][used]==1].tolist())
        if 'torch_rng' in s:
            torch.set_rng_state(s['torch_rng'].cpu());torch.cuda.set_rng_state(s['cuda_rng'].cpu());np.random.set_state(s['numpy_rng'])
        with np.load(folder/'training_routes.npz') as r:
            for a in rnd_names:route_hist[a][:start]=r[a][:start]
            probability_history[:start]=r['gate_prob'][:start];bias_history[:start]=r['gate_bias_before'][:start]
        if events.exists():
            lines=[json.loads(l) for l in events.read_text().splitlines() if l.endswith('}')]
            events.write_text(''.join(json.dumps(r)+'\n' for r in lines if r['step']<=start))
    writers={a:SummaryWriter(str(folder/a/'tensorboard'),filename_suffix='.from'+str(start)) for a in ARMS}
    def snapshot(step):
        nonlocal rate,wkl,bias
        # Each correction is the same count-based A0 update on label-free frequent
        # training references. Validation/confirmation never determine an assignment.
        with torch.no_grad():before=ent(cpu(gate_policy(models['gate'],other,stats,bias)[2]))
        feedback=[];start_bias=cpu(bias).tolist();previous_rate=rate
        now=before
        for _ in range(3):
            if now>1.5:break
            rate,bias,trial=calibrate_rate(models['gate'],fit_x,other,stats,bias,True)
            with torch.no_grad():now=ent(cpu(gate_policy(models['gate'],other,stats,bias)[2]))
            feedback.append(dict(**trial,entropy_after=now,selected_updates=120,
                unlabeled_frequent_selections=120*32,all_rate_trial_selections=len(RATES)*120*32,
                unique_frequent_reference_rows=len(fit_x)))
        snap=folder/f'step_{step:03}';snap.mkdir(exist_ok=True)
        used=order[:step*BATCH]
        extras={k:int(train[k][used].sum()) for k in ('raw_lengths','selector_input_tokens','bridge_input_tokens','final_lengths') if k in train}
        cnt=dict(step=step,rare_exposures=rawrare,unique_rare=len(unique),entity_input_tokens=ei,replay_input_tokens=wi,entity_targets=et,replay_targets=wt,
                 generated_u_tokens=len(used) if 'generated_u' in train else 0,generation_forward_prefix_tokens=extras)
        if 'world_id' in train:cnt.update(unique_rare_worlds=len(unique_worlds),unique_rare_queries=len(unique))
        if 'closure_id' in train:cnt['unique_rare_closures']=len(np.unique(train['closure_id'][used][train['frequency'][used]==1]))
        torchsave(snap/'adapters.pt',dict(step=step,models={a:e.state_dict() for a,e in models.items()},bias=bias.detach().clone(),rate=rate,
                                         counts=cnt,course_sha=cfg['course_sha'],normalizer_sha=digest(folder/'normalizer.pt')))
        wit=balanced(cal,12)[:8];wx=other[wit]
        ge=models['gate'];ge.train();p1=gate_policy(ge,wx,stats,bias)
        ge.eval();p2=gate_policy(ge,wx,stats,bias);rev=gate_policy(ge,wx.flip(0),stats,bias)
        ge.train()
        if not torch.equal(p1[2],p2[2]) or not torch.equal(p1[2],rev[2].flip(0)):raise RuntimeError('Non-deterministic deployment route')
        compressed(snap/'route_witness.npz',input=cpu(wx.float()),row_id=cal['row_id'][wit],bias=cpu(bias),
            train_route=cpu(p1[2]),eval_route=cpu(p2[2]),reverse_eval_route=cpu(rev[2].flip(0)),
            train_prob=cpu(p1[1]),eval_prob=cpu(p2[1]),reverse_eval_prob=cpu(rev[1].flip(0)))
        write_conditions(snap,m,models,stats,bias,seed,'calibration',(('orig',0),('key_edit',0)),classes,False)
        write_conditions(snap,m,models,stats,bias,seed,'validation',(('orig',0),('key_edit',0)),classes,False)
        wiki=snap/'wiki_dev.npz'
        if not wiki.exists():compressed(wiki,**wiki_measure(m,models,stats,bias,seed,'dev',True))
        with np.load(wiki) as w:
            delta={a:float(np.mean(w[a]-w['frozen_native'])) for a in ('course',*ARMS)}
        with np.load(snap/'calibration_d0_orig.npz') as ca,np.load(snap/'calibration_d0_key_edit.npz') as ck:
            sel=ca['frequency']==1;acc={a:float(np.mean((ca[a+'__pred4'][sel]==ca['answer_ids'][sel])&(ck[a+'__pred4'][sel]==ck['answer_ids'][sel]))) for a in ('course',*ARMS)}
            entropy=ent(ca['gate__route'])
        prior=rate
        if entropy<=1.5:
            rate,_,expect=calibrate_rate(models['gate'],fit_x,other,stats,bias,False)
        else:expect={}
        if max(delta.values())>.043:wkl=min(32.,wkl*1.5)
        entry=dict(**cnt,cal_rare=acc,cal_entropy=entropy,bias=cpu(bias).tolist(),rate_used=prior,rate_next=rate,next_calibration=expect,
                   wiki_dev_delta=delta,kl_next=wkl,cal_entropy_before_feedback=before,cal_entropy_after_feedback=now,
                   bias_before_feedback=start_bias,rate_before_feedback=previous_rate,feedback_training_only=feedback)
        descriptors.append(entry);dump(folder/'timeline.json',descriptors);dump(snap/'metrics.json',entry)
        compressed(folder/'training_routes.npz',row_id=trainids[:step],wiki_row=worder.reshape(600,REPLAY)[:step],step=np.arange(1,step+1),
                   gate_prob=probability_history[:step],gate_bias_before=bias_history[:step],**{a:route_hist[a][:step] for a in rnd_names})
        torchsave(resume,dict(step=step,models={a:e.state_dict() for a,e in models.items()},opts={a:o.state_dict() for a,o in opts.items()},
                  bias=bias,rate=rate,wkl=wkl,descriptors=descriptors,counts=(ei,wi,et,wt,rawrare,sorted(unique)),
                  torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),numpy_rng=np.random.get_state(),
                  order_payload='data_order.npz',data_order_sha=digest(folder/'data_order.npz')))
        # Future resume writes use os.replace, so this inode remains the exact state at this checkpoint.
        link=snap/'optimizer_and_rng.pt'
        if not link.exists():os.link(resume,link)
        print('fit',seed,step,'rare pairs',acc,'entropy',entropy,'wiki',delta,flush=True)
        for a in ARMS:
            writers[a].add_scalar('validation/calibration_pair_success',acc[a],et+wt);writers[a].add_scalar('validation/wiki_delta',delta[a],et+wt);writers[a].flush()
    begin=time.monotonic()
    try:
        if not descriptors:snapshot(0)
        for step in range(start+1,601):
            sl=slice((step-1)*BATCH,step*BATCH);wsl=slice((step-1)*REPLAY,step*REPLAY);row=take(train,order[sl])
            x,pos,wtarg,nw=batch_inputs(row,docs,worder[wsl],wpos[wsl])
            raw_pos=torch.cat((tensor(row['raw_lengths'][:,None]-1),pos[BATCH:])) if 'raw_lengths' in row else None
            cache=cache_at(m,x,pos,raw_pos);gate_input=getattr(cache,'routing_start',cache.start)
            base=baseline(m,cache);teacher=logits(m,native(m,x[BATCH:],pos[BATCH:])[:,0]);gold=tensor(row['answer_ids'])
            with torch.no_grad():_,p0,g=gate_policy(models['gate'],gate_input,stats,bias)
            probability_history[step-1]=cpu(p0[:,0]);bias_history[step-1]=cpu(bias)
            lab=torch.cat([tensor(row['family_id'])[:,None],g[BATCH:]])
            perm=make_order(seed,step,BATCH,REPLAY);rr=routes_for(lab,g,perm)
            for a in rnd_names:route_hist[a][step-1]=cpu(rr[a].flatten())
            for a in ('oracle','gate'):
                for slc in (slice(0,BATCH),slice(BATCH,None)):
                    if not np.array_equal(np.sort(route_hist[a][step-1,slc]),np.sort(route_hist['random_'+a][step-1,slc])):raise AssertionError('Load mismatch')
            ei+=int(row['lengths'].sum());wi+=nw;et+=BATCH;wt+=REPLAY
            if 'selector_input_tokens' in row:ei+=int(row['selector_input_tokens'].sum()+row['bridge_input_tokens'].sum())
            rare_mask=row['frequency']==1;rares=row['row_id'][rare_mask].tolist();rawrare+=len(rares);unique.update(rares)
            if 'world_id' in row:unique_worlds.update(row['world_id'][rare_mask].tolist())
            for a,e in models.items():
                gain,prob,_=gate_policy(e,gate_input,stats,bias if a=='gate' else None)
                selprob=prob.gather(-1,rr[a].unsqueeze(-1));st=1+(selprob-selprob.detach()) if a=='gate' else None
                h=adapted(m,cache,base,e,rr[a],gain,st);z=logits(m,h[:,0]);task=F.cross_entropy(z[:BATCH],gold)
                ce,kl=teacher_loss(z[BATCH:],teacher,wtarg);orth=e.orth();loss=task+WIKI_CE*ce+wkl*kl+ORTH*orth
                opts[a].zero_grad(set_to_none=True);loss.backward()
                grad=float(torch.nn.utils.clip_grad_norm_(e.parameters(),1.,error_if_nonfinite=True));opts[a].step()
                lm=float((BATCH*task+REPLAY*ce)/(BATCH+REPLAY))
                event=dict(step=step,arm=a,train_lm_loss=lm,total=float(loss),task_ce=float(task),wiki_ce=float(ce),kl=float(kl),kl_weight=wkl,
                    orth=float(orth),grad=grad,lr=LR,entity_input_tokens=ei,replay_input_tokens=wi,rare_exposures=rawrare,
                    unique_rare=len(unique),entity_targets=et,replay_targets=wt)
                if 'world_id' in row:event.update(unique_rare_worlds=len(unique_worlds),unique_rare_queries=len(unique))
                jsonl(events,event)
                for tag,y in [('train_lm_loss',lm),('train_total_loss',event['total']),('loss_component/wiki_ce_weighted',WIKI_CE*event['wiki_ce']),
                              ('loss_component/wiki_kl_weighted',wkl*event['kl']),('loss_component/orth_weighted',ORTH*event['orth'])]:
                    writers[a].add_scalar('tokens/'+tag,y,et+wt);writers[a].add_scalar('updates/'+tag,y,step)
                writers[a].add_scalar('updates/grad_norm',grad,step);writers[a].add_scalar('updates/learning_rate',LR,step)
                writers[a].add_scalar('progress/tokens_seen',et+wt,step)
            bias=next_bias(bias,torch.bincount(g.flatten(),minlength=4),rate)
            if step in STEPS:snapshot(step)
        assert [v['step'] for v in descriptors]==list(STEPS)
        dump(folder/'result.json',dict(seed=seed,steps=600,course_gate=course['gate'],arms=list(ARMS),timeline=descriptors,
                                      elapsed_s=time.monotonic()-begin,final_sha=digest(folder/'step_600/adapters.pt')))
    finally:
        for w in writers.values():w.close()
