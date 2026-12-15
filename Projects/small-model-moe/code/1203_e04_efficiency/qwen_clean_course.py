"""Fresh high-frequency common reader for the person-balanced replication."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from qwen_common import *
from qwen_auto import wiki_full
from qwen_binding import NativeBinding,packed,token_id
from qwen_course import split_score
from qwen_clean_auxiliary import RECEIPT as FULL_CODE_RECEIPT,measure as measure_full_code


GRID=(0,10,20,40,60,80,100,120,150,180,220,260,300,340,380,420,460,500,550,600,700,800,950,1100,1300,1500,1750,2000,2300,2600)
SCALES=(1.,.85,.7,.5,.35,.25)


def set_scale(m,state,alpha):
    with torch.no_grad():
        for key,param in m.updates.named_parameters():param.copy_(state[key]*(alpha if '.up.' in key else 1.))


def balanced_training_order(p,hi,steps,batch,seed):
    by_world={}
    for i in hi:by_world.setdefault(int(p['world_id'][i]),[]).append(int(i))
    worlds=np.array(sorted(by_world))
    rows=np.zeros((len(worlds),4),np.int64)
    for k,w in enumerate(worlds):
        members=sorted(by_world[int(w)],key=lambda i:p['query_actor'][i])
        if len(members)!=4 or p['query_actor'][members].tolist()!=[0,1,2,3]:raise ValueError('Course needs all four different query owners per world')
        if len(set(p['answer_ids'][members].tolist()))!=4:raise ValueError('Expected four different answers for the four people')
        rows[k]=members
    return rows[ordered(seed,np.arange(len(rows)),steps*(batch//4))].reshape(-1)


def train(seed):
    gate_path=ROOT/'results/qwen/person_audit/person_gate.json'
    if not gate_path.is_file() or not jread(gate_path)['requires_clean_replication']:raise RuntimeError('The prespecified independent shortcut calibration has not triggered replication')
    if OUT==ROOT/'results/qwen' or DATA==ROOT/'data_qwen_single':raise ValueError('Supply the distinct clean data and output directories')
    receipt=ROOT/'receipts/clean_panel_verified.json'
    if not receipt.is_file() or not (DATA/'data_audit.json').is_file():raise RuntimeError('Clean four-person records still await the independent data audit')
    independent=jread(receipt)
    if not independent.get('verified',False) or digest(DATA/'data_manifest.json') not in receipt.read_text():
        raise ValueError('The independent clean-panel receipt does not bind the current dataset manifest')
    use_data(DATA);dest=OUT/f'course_clean_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():
        if jread(dest/'result.json')['gate'] and FULL_CODE_RECEIPT.is_file():measure_full_code(seed)
        return
    tr=panel('train');hi=np.flatnonzero(np.isin(tr['frequency'],[16,8]));classes=candidates(tr)
    docs=[json.loads(l) for l in (DATA/'train.jsonl').open()]
    words={token_id(x) for i in hi for key in ('aliases','entities','choices') for x in docs[i][key]}
    if len(hi)==0:raise ValueError('Empty frequent training panel')
    m=LookupModel(seed,rank=64);params=list(m.updates.parameters());bind=NativeBinding(m,words)
    opt=torch.optim.AdamW(params,lr=.00075,weight_decay=0.);b=16;wb=12;order=balanced_training_order(tr,hi,GRID[-1],b,seed+620915)
    wt,_=langs('train');wd,dom=langs('dev');wo=ordered(seed+620916,np.arange(len(wt)),GRID[-1]*wb);wp=np.random.default_rng(seed+620917).integers(63,255,len(wo))
    wraw=wiki_full(m,wd,True);cfg=prepare_qkv_config(seed,'independent_person_balanced_common_reader');cfg.update(
        origin='original pretrained Qwen3-0.6B-Base; all six common QKV rank-64 updates zero at initialization. No previous E04 task weights or biased dossier are used.',
        clean_gate_sha=digest(gate_path),data_manifest=digest(DATA/'data_manifest.json'),data_audit_sha=digest(DATA/'data_audit.json'),independent_receipt_sha=digest(receipt),order_sha=sha_array(order),marks=GRID,scales=SCALES,rank=64,layers=list(range(12,18)),batch_originals=b,grouping='each training group asks the same four-person dossier about its four people; all answers and intermediate entities differ. Both forward versions for each question are seen.',
        objective='train-only public file supervision at decreasing probability, native role/owner/value binding at causal sentence ends, auxiliary u and final direct native answer, paired high-only necessary edits',
        deployment='bare original dossier, no oracle u, candidates or per-item file names',wiki='55,296 development positions for every eligible scaling, final independent confirmation at fixed 13,824 positions',max_steps=GRID[-1])
    dump(dest/'config.json',cfg);writer=SummaryWriter(str(dest/'tensorboard'));begin=time.monotonic()
    ct=dict(entity_input_tokens=0,replay_input_tokens=0,entity_targets=0,replay_targets=0,rare_training_exposures=0,extra_binding_labels=0,training_file_hints=0)
    hist=[];start=0;resume=dest/'resume.pt'
    if resume.exists():
        ck=torch.load(resume,map_location='cuda',weights_only=False);m.updates.load_state_dict(ck['state']);opt.load_state_dict(ck['opt'])
        ct=ck['ct'];hist=ck['hist'];start=ck['step']
        history=dest/'train.jsonl'
        if history.exists():
            keep=[]
            for line in history.read_text().splitlines():
                try:row=json.loads(line)
                except json.JSONDecodeError:break
                if row['step']<=start:keep.append(line)
            tmp=dest/'restored_train.jsonl';tmp.write_text(''.join(line+'\n' for line in keep));tmp.replace(history)
    def snap(step):
        state={k:v.detach().clone() for k,v in m.updates.state_dict().items()}
        for alpha in (SCALES if step>=120 else (1.,)):
            set_scale(m,state,alpha)
            val,raw=split_score(m,'calibration',classes);key=f'clean{step}_a{round(100*alpha):03}'
            entry=dict(step=step,id=key,scale=alpha,rare_both=val,wiki_delta=None,**ct);hist.append(entry)
            if .20<=val<=.45:
                w=wiki_full(m,wd);entry['wiki_delta']=float((w.astype(np.float64)-wraw).mean())
                compressed(dest/(key+'_wiki_dev.npz'),nll=w,native=wraw,domain=dom,position=wiki_dev_columns(True))
                compressed(dest/(key+'_calibration.npz'),**raw)
                m.save_adapter(dest/(key+'.pt'),dict(selected=entry,data_manifest=cfg['data_manifest']))
            writer.add_scalar('calibration/rare_pairs_'+str(alpha),val,step)
        set_scale(m,state,1.);dump(dest/'calibration.json',hist)
        torchsave(resume,dict(step=step,hist=hist,ct=ct,state=m.updates.state_dict(),opt=opt.state_dict()))
        writer.flush();print('clean course',seed,step,[(r['scale'],r['rare_both'],r['wiki_delta']) for r in hist if r['step']==step],flush=True)
    def viable():
        return sorted([r for r in hist if r['wiki_delta'] is not None and r['wiki_delta']<=.05],key=lambda z:(abs(z['rare_both']-.325),z['step'],-z['scale']))
    try:
        if not hist:snap(0)
        for step in range(start+1,GRID[-1]+1):
            ready=viable()
            if len(ready)>=2 and (.25<=ready[0]['rare_both']<=.405 or step>550):break
            rows=order[(step-1)*b:step*b];rr=np.r_[rows,rows]
            tag_rate=1. if step<180 else (.75 if step<420 else .4 if step<700 else .15 if step<950 else 0.)
            rng_seed=620918+step+7919*seed;rng=np.random.default_rng(rng_seed)
            uq,counts=np.unique(rr,return_counts=True)
            hints=int(np.dot((np.random.default_rng(rng_seed).random(len(uq))<tag_rate).astype(int),counts))
            (x,pos,owners,slots,ev,queries,gold),nt=packed(docs,rr,['orig']*b+['key_edit']*b,step,rng,tag_rate)
            opt.zero_grad(set_to_none=True);h,trace=m.forward_features(x,pos,capture=(13,16))
            z=logits(m,h);qy=F.cross_entropy(z[:,0],gold);qu=F.cross_entropy(z[:,1],queries[:,2])
            idx=torch.arange(b,device=x.device);a=gold[:b];e=gold[b:];margin=F.softplus(1-(z[idx,0,a]-z[idx,0,e])+(z[idx+b,0,a]-z[idx+b,0,e])).mean()
            aux,signals=bind.loss(trace,pos,owners,slots,ev,queries);coef=.85*max(0.,min(1.,(1800-step)/400))
            primary=qy+.55*qu+.65*margin+coef*aux;primary.backward();del z,trace,h
            sli=slice((step-1)*wb,step*wb);wx,pp,wg,nw=sparse_wiki_stream(wt,wo[sli],wp[sli]);teacher=logits(m,native(m,wx,pp)[:,0])
            ce,kl=teacher_loss(logits(m,m.forward_features(wx,pp)[0][:,0]),teacher,wg);(.15*ce+8*kl).backward()
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));opt.step()
            ct['entity_input_tokens']+=nt;ct['replay_input_tokens']+=nw;ct['entity_targets']+=4*b;ct['replay_targets']+=wb;ct['training_file_hints']+=hints
            if coef>0:ct['extra_binding_labels']+=3*len(slots)+6*len(rr)
            rec=dict(step=step,task_ce=float(qy),bridge_ce=float(qu),pair=float(margin),binding=float(aux),binding_weight=coef,teacher_file_rate=tag_rate,
                wiki_ce=float(ce),wiki_kl=float(kl),grad=norm,**signals,**ct);jsonl(dest/'train.jsonl',rec)
            lm=(2*b*(float(qy)+float(qu))+wb*float(ce))/(4*b+wb)
            writer.add_scalar('tokens/train_lm_loss',lm,ct['entity_targets']+ct['replay_targets']);writer.add_scalar('updates/train_lm_loss',lm,step);writer.add_scalar('updates/grad_norm',norm,step)
            if step in GRID:snap(step)
        chosen=None;checks=[]
        for j,r in enumerate(viable()[:2],1):
            st=torch.load(dest/(r['id']+'.pt'),map_location='cpu',weights_only=False);m.updates.load_state_dict(st['state'])
            part=f'course_reserve{j}';v,raw=split_score(m,part,classes);compressed(dest/(part+'_chosen.npz'),**raw)
            checks.append(dict(split=part,confirmed=v,cal_step=r['step'],id=r['id']))
            if .20<=v<=.45:chosen=r;break
        if chosen:m.save_adapter(dest/'adapter.pt',dict(selected=chosen,data_manifest=cfg['data_manifest']))
        dump(dest/'result.json',dict(seed=seed,gate=chosen is not None,selected=chosen,verification=checks,all_candidates=hist,data_root=str(DATA),
            data_manifest=cfg['data_manifest'],source_kind='clean_person_balanced_high_only_native_binding',elapsed=time.monotonic()-begin))
        if chosen and FULL_CODE_RECEIPT.is_file():measure_full_code(seed,model=m)
    finally:writer.close()
