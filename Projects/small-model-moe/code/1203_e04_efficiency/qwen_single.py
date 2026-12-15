"""Common course on the paired single-key/value conflict panel. Ordinary decisions see no hints."""
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from qwen_common import *
from qwen_course import split_score,wiki_score
from split_model import H,KV,HEAD

GRID=(0,5,10,15,20,25,30,40,50,60,75,90,110,135,160,185,210,240,275,310,350,400,460,530,610,700,800,900,1050,1200,1400,1600)
LAY=(12,13,14,15,16,17)
B=16; W=12


def probe_attention(trace,i,query,source):
    q=trace[i]['q'];k=trace[i]['k'].repeat_interleave(H//KV,1)
    qr=q.gather(2,query[:,None,:,None].expand(-1,H,-1,HEAD))
    z=(qr@k.transpose(-1,-2)).float()/(HEAD**.5)
    pos=torch.arange(k.shape[2],device=k.device)[None,None,None,:]
    lp=z.masked_fill(pos>query[:,None,:,None],-torch.inf).log_softmax(-1)
    lp=lp.gather(-1,source[:,None,:,None].expand(-1,H,-1,1))[...,0]
    return -torch.logsumexp(lp,dim=1).mean()+np.log(H)


def middle_lens(model,trace,position,choices,actual):
    tok=model.fp32_head[choices].detach();target=(choices==actual[:,None]).long().argmax(-1)
    ix=torch.arange(len(choices),device=choices.device)
    terms=[]
    for layer in (14,15):
        v=trace[layer]['x'][ix,position[:,0]].float()
        # This readout reuses the actual frozen token embeddings of the four possible intermediate entities.
        scores=35*F.cosine_similarity(v[:,None],tok,dim=-1)
        terms.append(F.cross_entropy(scores,target))
    return torch.stack(terms).mean()


def extra_context(docs,rows,step,seed):
    rng=np.random.default_rng(8510007+10000*seed+step);xp=[];ypos=[];truth=[];pcount=0
    # Teacher alternates a known bridge with a semantic paraphrase that must itself find the bridge.
    # Both forms come after the ordinary question and are absent at independent evaluation.
    phint=.90 if step<120 else (.65 if step<350 else .3)
    for row in rows:
        d=docs[row];loc=('home','work')[d['family_id']//2];col=('red','blue')[d['family_id']%2]
        text=d['text'];u=d['u'];alias=d['query_alias'];lines=text.splitlines()
        second=[line for line in lines if (' code ' in line or ' code.' in line) and ('red file' in line or 'blue file' in line)]
        if len(second)<2:raise ValueError(('Unrecognized single-entry table',d['id'],second,lines[-5:]))
        if rng.random()<phint:
            choose_short=rng.random()<(.70 if step<150 else .3)
            if choose_short:
                lines=([v for v in second if col+' file' in v] if rng.random()<.5 else second)
                text='\n'.join(lines)
            else:text=d['text']
            question=f'In the {col} file, what code is assigned to {u}?\nAnswer:'
        else:
            question=f'Look up {alias} in the {loc} file. What code does that place receive in the {col} file?\nAnswer:'
        tokens=TOK.encode(text+'\n'+question,add_special_tokens=False).ids
        xp.append(tokens);ypos.append(len(tokens)-1);truth.append(d['answer_ids']);pcount+=len(tokens)
    matrix=np.zeros((len(rows),max(map(len,xp))),np.int64)
    for j,t in enumerate(xp):matrix[j,:len(t)]=t
    return tensor(matrix),tensor(np.array(ypos)[:,None]),tensor(truth),pcount


def train(seed):
    single=ROOT/'data_qwen_single';use_data(single)
    folder=OUT/f'course_single_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return
    origin=OUT/f'course_{seed}'/'course_step_250.pt';src=jread(origin.parent/'calibration.json')
    inherited=next(r for r in src if r['step']==250)
    tr=panel('train');tf=panel('train','key_edit');ds=[json.loads(l) for l in (single/'train.jsonl').open()];cl=candidates(tr)
    hi=np.flatnonzero(np.isin(tr['frequency'],[16,8]));order=ordered(seed+120304,hi,GRID[-1]*B)
    wk,_=langs('train');wd,dom=langs('dev');wo=ordered(seed+77601,np.arange(len(wk)),GRID[-1]*W);wp=np.random.default_rng(seed+77107).integers(63,255,len(wo))
    m=LookupModel.from_checkpoint(origin);m.updates.requires_grad_(True);params=list(m.updates.parameters());opt=torch.optim.AdamW(params,lr=.00065,weight_decay=0.)
    original=wiki_score(m,wd,dom,True)
    cfg=prepare_qkv_config(seed,'single_key_value_common_course');cfg.update(schema='single-key/value v3, original four-path conflicts, low/high query BPE normalization',
        origin_sha=digest(origin),train_key_sha=digest(single/'train_key_edit.npz'),order_sha=sha_array(order),initial_counts=inherited,marks=GRID,
        train_only='early L12-14 and late L15-17 attention at SAME ordinary answer position supervise first/second evidence respectively; intermediate entity lens at L13/L14; explicit teacher hints randomly dropped; final ordinary y CE plus correct-teacher KL; paired evidence swap',
        when_to_pass='first cal .26-.40 with Wiki<=.05; allow .20-.45 if high/budget cutoff; fresh single-version course reserve only')
    dump(folder/'config.json',cfg);writer=SummaryWriter(str(folder/'tensorboard'))
    ct={k:inherited[k] for k in ('entity_input_tokens','replay_input_tokens','entity_targets','replay_targets')};ct['rare_training_exposures']=0
    hist=[];start=0;chk=folder/'resume.pt';begin=time.monotonic()
    if chk.exists():
        st=torch.load(chk,map_location='cuda',weights_only=False);m.updates.load_state_dict(st['state']);opt.load_state_dict(st['opt'])
        hist,ct,start=st['history'],st['counters'],st['step']
    def snap(step):
        value,raw=split_score(m,'calibration',cl);w=wiki_score(m,wd,dom);row=dict(step=step,rare_both=value,wiki_delta=float((w-original).mean()),**ct)
        hist.append(row);dump(folder/'calibration.json',hist);m.save_adapter(folder/f'course_step_{step}.pt',row)
        compressed(folder/f'cal_step_{step}.npz',**raw,wiki_dev_nll=w,wiki_native=original)
        torchsave(chk,dict(state=m.updates.state_dict(),opt=opt.state_dict(),history=hist,counters=ct,step=step))
        writer.add_scalar('validation/calibration_rare_pairs',value,ct['entity_targets']+ct['replay_targets']);writer.flush()
        print('single',seed,step,value,row['wiki_delta'],flush=True)
    def selected():
        viable=[r for r in hist if .20<=r['rare_both']<=.45 and r['wiki_delta']<=.05]
        if not viable:return None
        close=min(viable,key=lambda r:(abs(r['rare_both']-.325),r['step']))
        return close if .26<=close['rare_both']<=.40 or hist[-1]['rare_both']>.45 or hist[-1]['step']==GRID[-1] else None
    if not hist:snap(0)
    try:
      for step in range(start+1,GRID[-1]+1):
        if selected() is not None:break
        sel=order[(step-1)*B:step*B];raw=take(tr,sel);edit=take(tf,sel)
        row={k:np.concatenate((v,edit[k])) for k,v in raw.items()};x,pos=arrays(row,True)
        gold=tensor(row['answer_ids']);ug=tensor(row['u_ids']);uopts=tensor(row['u_choices'])
        tx,tp,tg,naux=extra_context(ds,sel,step,seed);opt.zero_grad(set_to_none=True)
        t=logits(m,m.forward_features(tx,tp)[0][:,0]);teacher_ce=F.cross_entropy(t,tg);(1.1*teacher_ce).backward()
        opts=tensor(raw['choices']);target=t.detach().gather(-1,opts);strong=target.argmax(-1)==tensor(raw['labels']);del t
        hv,trace=m.forward_features(x,pos,capture=LAY);z=logits(m,hv);yt=z[:,0]
        main=F.cross_entropy(yt,gold);bridge=F.cross_entropy(z[:,1],ug)
        ix=torch.arange(B,device=x.device);g0=gold[:B];g1=gold[B:]
        diff=(yt[ix,g0]-yt[ix,g1])-(yt[ix+B,g0]-yt[ix+B,g1]);paired=F.softplus(1-diff).mean()
        evi=tensor(row['evidence_pos']);first=torch.stack([probe_attention(trace,l,pos[:,:1],evi[:,:1]) for l in (12,13,14)]).mean()
        second=torch.stack([probe_attention(trace,l,pos[:,:1],evi[:,1:2]) for l in (15,16,17)]).mean()
        lens=middle_lens(m,trace,pos,uopts,ug)
        student=yt[:B].gather(-1,opts)
        distil=F.kl_div(F.log_softmax(student/1.5,-1),F.softmax(target/1.5,-1),reduction='none').sum(-1)*2.25
        kd=(distil*strong).sum()/strong.sum().clamp_min(1)
        loss=main+.4*bridge+.55*paired+.45*first+.45*second+.6*lens+.65*kd
        loss.backward();del z,trace,hv,yt,student
        sl=slice((step-1)*W,step*W);wx,pp,wg,nw=sparse_wiki_stream(wk,wo[sl],wp[sl]);ref=logits(m,native(m,wx,pp)[:,0])
        ce,kl=teacher_loss(logits(m,m.forward_features(wx,pp)[0][:,0]),ref,wg);(.15*ce+7*kl).backward()
        grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));opt.step()
        ct['entity_input_tokens']+=int((pos[:,-1]+1).sum())+naux;ct['replay_input_tokens']+=nw;ct['entity_targets']+=5*B;ct['replay_targets']+=W
        line=dict(step=step,main=float(main),bridge=float(bridge),teacher_ce=float(teacher_ce),teacher_correct=int(strong.sum()),
                  paired=float(paired),first_ptr=float(first),second_ptr=float(second),bridge_lens=float(lens),distil=float(kd),wiki_ce=float(ce),wiki_kl=float(kl),grad=grad,**ct)
        jsonl(folder/'train.jsonl',line);scored=ct['entity_targets']+ct['replay_targets'];lm=(2*B*(float(main)+float(bridge))+B*float(teacher_ce)+W*float(ce))/(5*B+W)
        writer.add_scalar('tokens/train_lm_loss',lm,scored);writer.add_scalar('updates/train_lm_loss',lm,step)
        writer.add_scalar('tokens/train_total_loss',float(loss+1.1*teacher_ce+.15*ce+7*kl),scored);writer.add_scalar('updates/grad_norm',grad,step)
        if step in GRID:snap(step)
      acceptable=sorted([r for r in hist if .20<=r['rare_both']<=.45 and r['wiki_delta']<=.05],key=lambda r:(abs(r['rare_both']-.325),r['step']))
      chosen=None;checks=[]
      for n,r in enumerate(acceptable[:2],1):
        m.updates.load_state_dict(torch.load(folder/f"course_step_{r['step']}.pt",map_location='cpu',weights_only=False)['state'])
        split=f'course_reserve{n}';v,rows=split_score(m,split,cl);compressed(folder/f'{split}_chosen.npz',**rows)
        checks.append(dict(split=split,confirmed=v,cal_step=r['step']))
        if .20<=v<=.45:chosen=r;break
      if chosen:m.save_adapter(folder/'adapter.pt',dict(selected=chosen,origin_sha=digest(origin),version='single'))
      dump(folder/'result.json',dict(seed=seed,gate=chosen is not None,selected=chosen,verification=checks,all_candidates=hist,
                 elapsed=time.monotonic()-begin,source_kind='single_key_value_late_early_query_distill',data_root=str(single),data_manifest=digest(single/'data_manifest.json')))
    finally:writer.close()
