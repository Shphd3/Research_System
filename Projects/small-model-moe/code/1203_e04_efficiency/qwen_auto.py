"""Common conditional reader. At deployment only ordinary text and one constant legend are available."""
import functools
import re
import time
import numpy as np
import torch
from torch.nn import functional as F

from qwen_common import *
from qwen_course import wiki_score


@functools.lru_cache(maxsize=1024)
def enc(txt):
    return tuple(TOK.encode(txt,add_special_tokens=False).ids)


FILES=(('home','work'),('red','blue'))
FIDS=np.array([[enc(' '+w)[0] for w in pair] for pair in FILES])
assert all(len(enc(' '+w))==1 for pair in FILES for w in pair)
SEL=(enc('\nThe first file named by the request is'),enc('\nThe second file named by the request is'))
MARKS=(0,2,4,6,8,10,12,15,20,25,30,35,40,50,60,75,90,110,135,160,200,250,320,400,500,650,800,1000,1250)


def raw_inputs(row):
    raw=[v[:int(n)].tolist() for v,n in zip(row['input_ids'],row['lengths'])]
    aliases=[]
    for seq in raw:
        text=TOK.decode(seq);query=[line for line in text.splitlines() if line.startswith('?')][-1]
        aliases.append(re.search(r'\b([A-Z]X)\b',query).group(1))
    return raw,aliases


def padded(seqs,positions,device):
    l=max(map(len,seqs));a=np.zeros((len(seqs),l),np.int64)
    for i,q in enumerate(seqs):a[i,:len(q)]=q
    return torch.as_tensor(a,device=device),torch.as_tensor(positions,device=device,dtype=torch.long)


def file_arrays(raw,device):
    seq=[s+list(SEL[0])+list(SEL[1]) for s in raw]
    pos=[[len(s)+len(SEL[0])-1,len(t)-1] for s,t in zip(raw,seq)]
    return padded(seq,pos,device),np.array(list(map(len,seq)),dtype=np.int32)


def choose_files(z):
    ids=torch.as_tensor(FIDS,device=z.device)
    return torch.stack([z[:,i,ids[i]].argmax(-1) for i in range(2)],dim=1)


def first_arrays(raw,aliases,predicted,device):
    seq=[s+list(enc(f"\nThe {FILES[0][v[0]]} file sends {al} to")) for s,al,v in zip(raw,aliases,predicted)]
    return padded(seq,[[len(s)-1] for s in seq],device),np.array(list(map(len,seq)),dtype=np.int32)


def second_arrays(raw,predicted,generated):
    # The inserted codes for files and entity are model predictions. No dossier field or answer label is read.
    return [s+list(enc(f"\nIn the {FILES[1][p[1]]} file, what code is assigned to"))+[int(v)]+list(enc('?\nAnswer:'))
            for s,p,v in zip(raw,predicted,generated)]


def select_inputs(model,row,with_grad=False):
    dev=model.fp32_head.device;raw,alias=raw_inputs(row)
    (x,p),n=file_arrays(raw,dev)
    z=logits(model,model.forward_features(x,p)[0]);pred=choose_files(z).detach().cpu().numpy()
    (a,ap),nr=first_arrays(raw,alias,pred,dev)
    score_u=logits(model,model.forward_features(a,ap)[0][:,0])
    gener=score_u.detach().argmax(-1).cpu().numpy()
    y=second_arrays(raw,pred,gener);yp=np.array(list(map(len,y)),np.int32)
    data=dict(raw_lengths=np.array(list(map(len,raw)),np.int32),selector_input_tokens=n,
              bridge_input_tokens=nr,generated_u=gener.astype(np.int32),predicted_files=pred.astype(np.int8),final_lengths=yp)
    return y,data,(z,score_u) if with_grad else (None,None)


@torch.inference_mode()
def transform(model,row,batch=24):
    seq=[];big={}
    for start in range(0,len(row['lengths']),batch):
        ix=np.arange(start,min(len(row['lengths']),start+batch));short=take(row,ix)
        ys,data,_=select_inputs(model,short);seq.extend(ys);merge(big,data)
    data=concat(big);mat=np.zeros((len(seq),max(map(len,seq))),np.int32)
    for i,s in enumerate(seq):mat[i,:len(s)]=s
    return dict(data,input_ids=mat,lengths=data['final_lengths'])


def formal_panel(model,seed,split,variant='orig',distance=0):
    base=panel(split,variant,distance)
    seal=jread(OUT/'qualified_courses.json')
    if seal.get('deployment')!='generated_files_and_u':return base
    if split=='test' and not (OUT/'selection.json').is_file():raise RuntimeError('Formal test is still closed')
    folder=OUT/f'autoregressive_inputs_{seed}';folder.mkdir(exist_ok=True)
    name=f'{split}_{variant}_{distance}';file=folder/(name+'.npz');meta=folder/(name+'.json')
    modelhash=seal['seeds'][str(seed)]['sha256']
    if meta.is_file():
        rec=jread(meta)
        if rec['course']!=modelhash or digest(file)!=rec['sha256']:raise RuntimeError('Model-generated prefix bank changed')
        with np.load(file) as z:aug={k:z[k] for k in z.files}
    else:
        aug=transform(model,base)
        compressed(file,**aug);dump(meta,dict(course=modelhash,sha256=digest(file),rows=len(aug['lengths']),
            generated_file_labels='predicted by fixed native model, independent of family field',generated_u='full vocabulary greedy',source_sha=sha_array(base['input_ids'])))
    return {**base,**aug}


@torch.inference_mode()
def wiki_full(model,data,raw=False):
    out=[];fields=np.arange(63,255)
    for off in range(0,len(data),4):
        ids=tensor(np.asarray(data[off:off+4]).copy());pp=tensor(np.broadcast_to(fields,(len(ids),len(fields))).copy())
        h=native(model,ids,pp) if raw else model.forward_features(ids,pp)[0]
        out.append(score_nll(model,h,ids,pp))
    return np.concatenate(out)


@torch.inference_mode()
def cal_score(model,split,classes):
    outputs=[]
    for v in ('orig','key_edit'):
        p=panel(split,v);ix=rare_indices(p);r=take(p,ix);z=transform(model,r);extra={}
        for start in range(0,len(ix),32):
            ii=np.arange(start,min(len(ix),start+32));rr=take(r,ii)
            rr.update(input_ids=z['input_ids'][ii],lengths=z['lengths'][ii]);x,pos=arrays(rr)
            merge(extra,dense_outputs(model.forward_features(x,pos)[0][:,0],model,rr,classes))
        scored=concat(extra)
        outputs.append(dict(orig_gold=r['answer_ids'],family=r['family_id'],row=r['row_id'],u_true=r['u_ids'],**scored,
            **{k:v for k,v in z.items() if k not in ('input_ids','lengths')}))
    a,b=outputs;ok=(a['orig_gold']==a['pred4'])&(b['orig_gold']==b['pred4'])
    files=(a['predicted_files']==np.stack((a['family']//2,a['family']%2),1)).all(1)
    val=dict(rare_both=float(ok.mean()),first_u_full_vocab=float((a['u_true']==a['generated_u']).mean()),
             both_files=float(files.mean()),orig=float((a['pred4']==a['orig_gold']).mean()))
    raw={'orig_'+k:t for k,t in a.items()};raw.update({'key_'+k:t for k,t in b.items()});return val,raw


def train(seed):
    dr=ROOT/'data_qwen_legend';use_data(dr);folder=OUT/f'course_auto_{seed}';folder.mkdir(exist_ok=True)
    if (folder/'result.json').is_file():return
    # One identical high-frequency-only recipe across seeds, before any held-out test.
    src=OUT/f'course_single_{seed}'/'course_step_400.pt'
    previous=next(r for r in jread(src.parent/'calibration.json') if r['step']==400)
    tr=panel('train');edit=panel('train','key_edit');cl=candidates(tr);batch=16;wk=12
    hi=np.flatnonzero(np.isin(tr['frequency'],[16,8]));order=ordered(seed+128307,hi,MARKS[-1]*batch)
    m=LookupModel.from_checkpoint(src);m.updates.requires_grad_(True);up=list(m.updates.parameters());opt=torch.optim.AdamW(up,lr=.0004,weight_decay=0)
    wt,_=langs('train');wd,dom=langs('dev');wo=ordered(seed+910061,np.arange(len(wt)),MARKS[-1]*wk);wp=np.random.default_rng(seed+121508).integers(63,255,len(wo));native_w=wiki_score(m,wd,dom,True)
    cfg=prepare_qkv_config(seed,'autoregressive_common_course');cfg.update(origin=str(src),origin_sha=digest(src),order_sha=sha_array(order),marks=MARKS,
        operator_input='one identical legend for all ordinary inputs, no query-specific table names; model independently scores home/work and red/blue at two fixed native-token positions',
        y_input='ordinary question and constant legend, followed by the model-selected second file and a single full-vocabulary argmax intermediate; the source alias is copied literally from the ordinary query only',
        gateway='20-45% independent original+key pairs; Wiki <=.05; new auto_reserves never previously seen',
        loss='Full-vocabulary file words (high-frequency training only), intermediate entity and self-fed ordinary final answer with original+key margin and native Wiki replay/KL',
        counting='One selector forward, one unrestricted intermediate forward and one final forward per row; all three full prompt lengths count, for every arm. Only second-stage adapters trained during comparison.')
    dump(folder/'config.json',cfg);writer=SummaryWriter(str(folder/'tensorboard'))
    ct={k:previous[k] for k in ('entity_input_tokens','replay_input_tokens','entity_targets','replay_targets')};ct.update(generated_bridge_tokens=0,extra_file_targets=0,rare_training_exposures=0)
    resume=folder/'resume.pt';hist=[];start=0;begin=time.monotonic()
    if resume.is_file():
        s=torch.load(resume,map_location='cuda',weights_only=False);m.updates.load_state_dict(s['state']);opt.load_state_dict(s['opt']);hist,ct,start=s['hist'],s['ct'],s['step']
    full_native=None
    def snap(step):
        nonlocal full_native
        var,raw=cal_score(m,'calibration',cl);w=wiki_score(m,wd,dom)
        sparse=float((w-native_w).mean());full=None
        if .20<=var['rare_both']<=.45:
            if full_native is None:full_native=wiki_full(m,wd,True)
            obs=wiki_full(m,wd);full=float((obs-full_native).mean())
            compressed(folder/f'wiki_dev_full_{step}.npz',nll=obs,native=full_native,domain=dom,position=wiki_dev_columns(True))
        rec=dict(step=step,**var,wiki_delta=(full if full is not None else sparse),wiki_delta_dev_sparse=sparse,wiki_delta_dev_full=full,**ct);hist.append(rec);dump(folder/'calibration.json',hist)
        m.save_adapter(folder/f'course_step_{step}.pt',rec)
        compressed(folder/f'cal_step_{step}.npz',**raw,wiki_dev_nll=w,wiki_native=native_w)
        torchsave(resume,dict(step=step,hist=hist,ct=ct,state=m.updates.state_dict(),opt=opt.state_dict()))
        writer.add_scalar('validation/rare_pairs',var['rare_both'],step);writer.flush()
        print('auto',seed,rec,flush=True)
    def eligible():return sorted([r for r in hist if .20<=r['rare_both']<=.45 and r['wiki_delta']<=.05],key=lambda r:(abs(r['rare_both']-.325),r['step']))
    try:
        if not hist:snap(0)
        for step in range(start+1,MARKS[-1]+1):
            ok=eligible()
            if ok and (.26<=ok[0]['rare_both']<=.40 or hist[-1]['rare_both']>.45):break
            sel=order[(step-1)*batch:step*batch];raw=take(tr,sel);key=take(edit,sel)
            row={k:np.concatenate((a,key[k])) for k,a in raw.items()}
            gold=tensor(row['answer_ids']);ug=tensor(row['u_ids']);fam=row['family_id']
            tf=tensor(FIDS[np.array([0,1])[None,:],np.stack((fam//2,fam%2),1)])
            opt.zero_grad(set_to_none=True);ys,extra,(zf,zu)=select_inputs(m,row,True)
            files=F.cross_entropy(zf.flatten(0,1),tf.flatten());bridge=F.cross_entropy(zu,ug);(.6*files+.8*bridge).backward()
            del zf,zu
            xx,pp=padded(ys,[[len(s)-1] for s in ys],gold.device)
            zy=logits(m,m.forward_features(xx,pp)[0][:,0]);ans=F.cross_entropy(zy,gold);i=torch.arange(batch,device=gold.device);g=gold[:batch];k=gold[batch:]
            margin=F.softplus(1-(zy[i,g]-zy[i,k])+(zy[i+batch,g]-zy[i+batch,k])).mean();(ans+.35*margin).backward();del zy
            rr=slice((step-1)*wk,step*wk);wx,pp,wg,nw=sparse_wiki_stream(wt,wo[rr],wp[rr]);ref=logits(m,native(m,wx,pp)[:,0])
            ce,kl=teacher_loss(logits(m,m.forward_features(wx,pp)[0][:,0]),ref,wg);(.15*ce+7*kl).backward()
            norm=float(torch.nn.utils.clip_grad_norm_(up,1.,error_if_nonfinite=True));opt.step()
            ct['entity_input_tokens']+=int(sum(extra[k].sum() for k in ('selector_input_tokens','bridge_input_tokens','final_lengths')));ct['replay_input_tokens']+=nw
            ct['entity_targets']+=8*batch;ct['replay_targets']+=wk;ct['generated_bridge_tokens']+=2*batch;ct['extra_file_targets']+=4*batch
            rec=dict(step=step,file_ce=float(files),u_ce=float(bridge),y_ce=float(ans),pair=float(margin),grad=norm,wiki_ce=float(ce),kl=float(kl),**ct);jsonl(folder/'train.jsonl',rec)
            lm=(2*batch*(2*float(files)+float(bridge)+float(ans))+wk*float(ce))/(8*batch+wk)
            writer.add_scalar('tokens/train_lm_loss',lm,ct['entity_targets']+ct['replay_targets']);writer.add_scalar('updates/train_lm_loss',lm,step);writer.add_scalar('updates/grad_norm',norm,step)
            if step in MARKS:snap(step)
        chosen=None;checks=[]
        for j,r in enumerate(eligible()[:2],1):
            m.updates.load_state_dict(torch.load(folder/f"course_step_{r['step']}.pt",map_location='cpu',weights_only=False)['state'])
            v,raw=cal_score(m,f'auto_reserve{j}',cl);compressed(folder/f'auto_reserve{j}_chosen.npz',**raw)
            checks.append(dict(split=f'auto_reserve{j}',confirmed=v['rare_both'],cal_step=r['step'],**v))
            if .20<=v['rare_both']<=.45:chosen=r;break
        if chosen:m.save_adapter(folder/'adapter.pt',dict(selected=chosen,origin_sha=digest(src),version='auto'))
        dump(folder/'result.json',dict(seed=seed,gate=chosen is not None,selected=chosen,verification=checks,all_candidates=hist,
            data_root=str(dr),data_manifest=digest(dr/'data_manifest.json'),source_kind='public_global_legend_native_model_generated_files_and_u',elapsed=time.monotonic()-begin))
    finally:writer.close()
