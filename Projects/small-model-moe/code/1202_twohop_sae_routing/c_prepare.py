"""Fresh per-base C1 / C2 dictionaries and strict train/validation/test routing."""
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from torch.utils.tensorboard import SummaryWriter

from c_common import (
    DATA, OUT, TOKENIZER, atomic, checkpoint, cross_template, folder, hist, json_rows,
    open_panel, prefix, Spherical, text_row, tokenize
)
from reasoning_clusters import Dictionary


def warmup(model, panel, seed, path):
    train=open_panel(DATA,'train',False,panel=='endpoint')
    order=np.random.default_rng(seed+301).permutation(len(train['labels']))
    adapter = model.warm_adapter() if hasattr(model, 'warm_adapter') else model.raw.attn.adapters
    adapter.requires_grad_(True)
    if (path/'warm.pt').exists():
        payload=torch.load(path/'warm.pt',map_location='cuda',weights_only=True)
        adapter.load_state_dict(payload['adapter'])
        adapter.requires_grad_(False)
        return
    if hasattr(model,'render'):train=model.render(train)
    writer=SummaryWriter(str(path/'warm_tensorboard'))
    opt=torch.optim.AdamW(adapter.parameters(),lr=3e-4,weight_decay=0)
    pref=0
    with (path/'warm.jsonl').open('w',buffering=1) as log:
        import json
        for step in range(150):
            ix=order[32*step:32*(step+1)]
            ids,lens=prefix(train,ix,'cuda')
            logits=model.logits(ids,lens,None,None)
            y=torch.as_tensor(train['labels'][ix],device='cuda',dtype=torch.long)
            loss=F.cross_entropy(logits,y)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True);opt.step()
            pref+=int(lens.sum())
            n=(step+1)*32
            for tag,idx in [('tokens/train_lm_loss',n),('updates/train_lm_loss',step+1),('tokens/train_total_loss',n)]:
                writer.add_scalar(tag,loss.item(),idx)
            writer.add_scalar('progress/tokens_seen',n,step+1)
            if step<3 or n%320==0:
                row=dict(update=step+1,prediction_tokens=n,prefix_tokens=pref,loss=float(loss),gradient_norm=float(norm))
                log.write(json.dumps(row)+'\n')
    writer.close()
    checkpoint(path/'warm.pt',dict(adapter=adapter.state_dict(),updates=150,prediction_tokens=4800,prefix_tokens=pref))
    adapter.requires_grad_(False)


@torch.no_grad()
def extract(model,tok,rows,variant):
    features=[];stats=[]
    for start in range(0,len(rows),64):
        chunk=rows[start:start+64]
        ids,lens=tokenize(tok,[text_row(r,variant) for r in chunk])
        h,b,e = model.features(ids,lens)
        features.append(h.cpu());stats.append(torch.stack([b,e],dim=-1).cpu())
    return torch.cat(features).cuda(),torch.cat(stats).numpy()


def fit_dictionary(h,seed):
    torch.manual_seed(seed+121)
    d=Dictionary(h.size(1),2048,16).cuda()
    d.mean.copy_(h.mean(0));d.scale.copy_((h-d.mean).square().mean().sqrt().clamp_min(1e-6))
    opt=torch.optim.Adam(d.parameters(),lr=.001)
    gen=torch.Generator().manual_seed(seed+37)
    for _ in range(15):
        for ix in torch.randperm(len(h),generator=gen).split(128):
            x=h[ix]
            pred,_=d(x)
            loss=(pred-x).square().mean()/d.scale.square()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return d.requires_grad_(False)


@torch.no_grad()
def encode(dic,h):
    return torch.cat([dic.code(part) for part in h.split(128)])


@torch.no_grad()
def quality(dic,h):
    rr=[];codes=[]
    for part in h.split(128):
        r,z=dic(part);rr.append(r);codes.append(z)
    r=torch.cat(rr);c=torch.cat(codes)
    return dict(n=len(h),residual_centered=float((r-h).square().sum()/(h-h.mean(0)).square().sum()),
                mean_l0=float((c>0).float().sum(1).mean()),active=int((c>0).any(0).sum()))


def prepare(model,panel,seed):
    path=folder(panel,seed);path.mkdir(parents=True,exist_ok=True)
    if (path/'prepare.json').exists():return
    tok=Tokenizer.from_file(str(TOKENIZER))
    warmup(model,panel,seed,path)
    train=json_rows('train'); val=json_rows('val');test=json_rows('test')
    h,stat=extract(model,tok,train,'base')
    train_par,_=extract(model,tok,train[:4096],'paraphrase')
    means={'base':h[:4096].mean(0),'paraphrase':train_par.mean(0)}
    data=h-means['base'];dictfit=torch.cat([data[:4096],train_par-means['paraphrase']])
    dic=fit_dictionary(dictfit,seed)
    checkpoint(path/'sae.pt',dict(state=dic.state_dict(),template_means={k:v.cpu() for k,v in means.items()}))
    tr=encode(dic,data)
    # Store sparse values (positive top k) in the serialized router. Gate gets the same frozen non-BOS write.
    calibration=train[4096:5120]
    h_t,_=extract(model,tok,calibration,'table_edit')
    h_q,_=extract(model,tok,calibration,'query_edit')
    base=tr[4096:5120];zt=encode(dic,h_t-means['base']);zq=encode(dic,h_q-means['base'])
    q=(zq-base).square().mean(0);noise=(zt-base).square().mean(0)
    active=((base>0)|(zt>0)|(zq>0)).sum(0)>=8
    score = q/(noise + .01*(q[active]+noise[active]).median().clamp_min(1e-8))
    score = score.masked_fill(~active,-float('inf'))
    if not active.any():raise ValueError('No sufficiently active features for C2')
    take = min(256,max(1,int(active.sum())//4))
    mask=torch.zeros_like(score);mask[score.topk(take).indices]=1.
    ck={'c1':torch.ones_like(mask),'c2':mask}
    methods={k:Spherical(seed).fit((tr[:4096]*m).contiguous()) for k,m in ck.items()}
    checkpoint(path/'routers.pt',dict(centers={k:km.centers.cpu() for k,km in methods.items()},
                masks={k:m.cpu() for k,m in ck.items()},sensitivity_numerator=q.cpu(),sensitivity_denominator=noise.cpu()))
    routes={};gates={}
    results={'seed':seed,'panel':panel,'dictionary_fit_base_examples':4096,'fit_templates':['base','paraphrase'],
             'calibration_examples':len(calibration),'c2_features':take,'phase':'train-only fitted', 'quality':{},'selectivity':{},'loads':{},'exclusion':{}}
    examples=[]
    rng=np.random.default_rng(seed+810)
    for split,rows in [('train',train),('val',val),('test',test)]:
        hb,sb=(h,stat) if split=='train' else extract(model,tok,rows,'base')
        centered=hb-means['base'];gates[split]=centered.cpu().numpy().astype(np.float16)
        zb=tr if split=='train' else encode(dic,centered)
        results['quality'][split]=quality(dic,centered)
        results['exclusion'][split]=dict(first_position_attention=float(sb[:,0].mean()),first_position_write_over_total_energy=float(sb[:,1].mean()))
        if split!='train':
            hp,sp=extract(model,tok,rows,'paraphrase');zp=encode(dic,hp-means['paraphrase'])
            results['quality'][split+'_paraphrase']=quality(dic,hp-means['paraphrase'])
        for method,km in methods.items():
            z=km.predict(zb*ck[method]);routes[split+'_'+method]=z
            results['loads'][split+'_'+method]=hist(z)
            if split=='train':continue
            zz=km.predict(zp*ck[method]);routes[split+'_'+method+'_paraphrase']=zz
            info,diff=cross_template(rows,z,zz)
            routes[split+'_'+method+'_triplet_delta']=diff
            results['selectivity'][split+'_'+method]=info
            results['loads'][split+'_'+method+'_paraphrase']=hist(zz)
            if split=='test':
                for k in range(4):
                    pool=[(i,'base') for i in np.flatnonzero(z==k)]+[(i,'paraphrase') for i in np.flatnonzero(zz==k)]
                    rng.shuffle(pool);selected=[]
                    # Stratify by text variant when both occur, then sample remaining without repeated base ID.
                    for target in ('base','paraphrase',None):
                        candidates=[(i,t) for i,t in pool if i not in [a for a,_ in selected] and (target is None or t==target)]
                        if candidates:selected.append(candidates[0])
                    for i,t in selected:
                        r=rows[i]
                        examples.append(dict(method=method,cluster=k,template=t,id=r['id'],family=r['gold']['family'],prompt=text_row(r,t),answer=r['answer']))
    import json
    (path/'cluster_examples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in examples))
    np.savez_compressed(path/'routes.npz',**routes)
    np.savez(path/'gate_inputs.npz',**gates)
    atomic(path/'prepare.json',results)
