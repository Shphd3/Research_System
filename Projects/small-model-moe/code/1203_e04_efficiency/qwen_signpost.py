"""Frequent-only public-file-signpost course, native single-forward ordinary scoring."""
import time
import numpy as np
import torch
from torch.nn import functional as F

from qwen_binding import NativeBinding,packed,token_id
from qwen_common import *
from qwen_course import split_score,wiki_score
from qwen_single import GRID


def expanded(start,seed,rank=64):
    saved=torch.load(start,map_location='cpu',weights_only=False)
    m=LookupModel(seed,rank=rank)
    with torch.no_grad():
        for name,block in m.updates.items():
            oldrank=saved['rank'];block.down[:,:oldrank].copy_(saved['state'][name+'.down'])
            for i,up in enumerate(block.up):
                up[:,:oldrank].copy_(saved['state'][f'{name}.up.{i}'])
    return m


def train(seed):
    dr=ROOT/'data_qwen_signpost';use_data(dr)
    folder=OUT/f'course_signpost_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').is_file():return
    origin=OUT/f'course_{seed}'/'course_step_250.pt'
    inherited=next(r for r in jread(origin.parent/'calibration.json') if r['step']==250)
    tr=panel('train');hi=np.flatnonzero(np.isin(tr['frequency'],[16,8]));classes=candidates(tr)
    docs=[json.loads(l) for l in (dr/'train.jsonl').open()]
    words={token_id(x) for i in hi for key in ('aliases','entities','choices') for x in docs[i][key]}
    m=expanded(origin,seed);teacher=NativeBinding(m,words);par=list(m.updates.parameters())
    opt=torch.optim.AdamW(par,lr=.00085,weight_decay=0.);b=16;wb=12
    grid=tuple(sorted(set(GRID+(1900,2200,2500))))
    order=ordered(seed+433001,hi,grid[-1]*b)
    dk,_=langs('train');wd,dom=langs('dev');wo=ordered(seed+61031,np.arange(len(dk)),grid[-1]*wb)
    wp=np.random.default_rng(seed+191123).integers(63,255,len(wo));wiki0=wiki_score(m,wd,dom,True)
    cfg=prepare_qkv_config(seed,'signposted_binding');cfg.update(rank=64,base_origin=str(origin),base_sha=digest(origin),
        panel_hash=digest(dr/'data_manifest.json'),order_sha=sha_array(order),batch_pairs=b,marks=grid,
        mark_protocol='Early checking and reserve calibration identical to the single-entry version. No natural-language hint contains the bridge or code.',
        objective='High-frequency only; native Q/K/V role, owner and code at complete causal sentence end. Dedicated ordinary heads L13.H3 and L16.H7; both external losses disappear by 1700. Files and answer positions are never parsed by the ordinary inference model.',
        attention_context='3 factual lines, then 5, 9 and all 18 with native full-document mixing. Same explicit English file labels in all training and deployment prompts',
        coefficients={'lr':.00085,'wiki_ce':.15,'wiki_kl':7,'binding':.85,'middle_ce':.55,'pair_margin':.65},inherited_counts=inherited)
    dump(folder/'config.json',cfg);writer=SummaryWriter(str(folder/'tensorboard'));start=0;hist=[];begin=time.monotonic()
    ct={k:inherited[k] for k in ('entity_input_tokens','replay_input_tokens','entity_targets','replay_targets')};ct.update(rare_training_exposures=0,extra_binding_labels=0)
    resume=folder/'resume.pt'
    if resume.exists():
        st=torch.load(resume,map_location='cuda',weights_only=False);m.updates.load_state_dict(st['state']);opt.load_state_dict(st['opt'])
        hist,ct,start=st['history'],st['counters'],st['step']
    def snap(step):
        val,raw=split_score(m,'calibration',classes);w=wiki_score(m,wd,dom)
        r=dict(step=step,rare_both=val,wiki_delta=float((w-wiki0).mean()),**ct)
        hist.append(r);dump(folder/'calibration.json',hist);m.save_adapter(folder/f'course_step_{step}.pt',r)
        compressed(folder/f'cal_step_{step}.npz',**raw,wiki_dev_nll=w,wiki_native=wiki0)
        torchsave(resume,dict(state=m.updates.state_dict(),opt=opt.state_dict(),history=hist,counters=ct,step=step))
        writer.add_scalar('validation/rare_pairs',val,step);writer.add_scalar('validation/wiki_delta',r['wiki_delta'],step);writer.flush()
        print('signpost',seed,step,val,r['wiki_delta'],flush=True)
    def eligible():
        return sorted([r for r in hist if .20<=r['rare_both']<=.45 and r['wiki_delta']<=.05],key=lambda v:(abs(v['rare_both']-.325),v['step']))
    try:
        if not hist:snap(0)
        for step in range(start+1,grid[-1]+1):
            ready=eligible()
            if ready and (.26<=ready[0]['rare_both']<=.40 or hist[-1]['rare_both']>.45):break
            rows=order[(step-1)*b:step*b];r=np.r_[rows,rows];variants=['orig']*b+['key_edit']*b
            (x,pos,owners,slots,ev,query,gold),n=packed(docs,r,variants,step,np.random.default_rng(871003+step+7919*seed))
            m.zero_grad(set_to_none=True);h,traces=m.forward_features(x,pos,capture=(13,16))
            yy=logits(m,h);ce=F.cross_entropy(yy[:,0],gold);cu=F.cross_entropy(yy[:,1],query[:,2])
            rg=torch.arange(b,device=x.device);a=gold[:b];e=gold[b:]
            margin=F.softplus(1-(yy[rg,0,a]-yy[rg,0,e])+(yy[rg+b,0,a]-yy[rg+b,0,e])).mean()
            bind,extra=teacher.loss(traces,pos,owners,slots,ev,query)
            coef=.85*max(0.,min(1.,(1700-step)/350))
            loss=ce+.55*cu+.65*margin+coef*bind;loss.backward();del yy,h,traces
            rr=slice((step-1)*wb,step*wb);wx,pp,wg,nw=sparse_wiki_stream(dk,wo[rr],wp[rr])
            teacher_logits=logits(m,native(m,wx,pp)[:,0]);wc,kl=teacher_loss(logits(m,m.forward_features(wx,pp)[0][:,0]),teacher_logits,wg)
            (.15*wc+7*kl).backward();grad=float(torch.nn.utils.clip_grad_norm_(par,1.,error_if_nonfinite=True));opt.step()
            ct['entity_input_tokens']+=n;ct['entity_targets']+=4*b;ct['replay_input_tokens']+=nw;ct['replay_targets']+=wb
            if coef>0:ct['extra_binding_labels']+=len(slots)*3+len(r)*6
            total=float(loss.detach()+.15*wc.detach()+7*kl.detach())
            lm=(2*b*(float(ce)+float(cu))+wb*float(wc))/(4*b+wb)
            item=dict(step=step,ce=float(ce),bridge=float(cu),pair_margin=float(margin),native_binding=float(bind),
                      teacher_weight=coef,wiki_ce=float(wc),wiki_kl=float(kl),total=total,grad=grad,**extra,**ct);jsonl(folder/'train.jsonl',item)
            writer.add_scalar('updates/train_lm_loss',lm,step);writer.add_scalar('tokens/train_lm_loss',lm,ct['entity_targets']+ct['replay_targets'])
            writer.add_scalar('updates/grad_norm',grad,step)
            if step in grid:snap(step)
        chosen=None;checks=[]
        for j,r in enumerate(eligible()[:2],1):
            m.updates.load_state_dict(torch.load(folder/f"course_step_{r['step']}.pt",map_location='cpu',weights_only=False)['state'])
            split=f'course_reserve{j}';v,raw=split_score(m,split,classes);compressed(folder/(split+'_chosen.npz'),**raw)
            checks.append(dict(split=split,cal_step=r['step'],confirmed=v))
            if .20<=v<=.45:chosen=r;break
        if chosen:m.save_adapter(folder/'adapter.pt',dict(selected=chosen,origin_sha=digest(origin),version='signpost'))
        dump(folder/'result.json',dict(seed=seed,gate=chosen is not None,selected=chosen,verification=checks,
            all_candidates=hist,data_root=str(dr),data_manifest=digest(dr/'data_manifest.json'),
            source_kind='public_signpost_native_qkv_sentence_binding',elapsed=time.monotonic()-begin))
    finally:writer.close()
