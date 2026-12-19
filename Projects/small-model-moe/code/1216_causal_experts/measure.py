"""Measure untouched text and paired questions. Metadata is used by this module only."""
import numpy as np
import torch
import json
from util import ROOT,save

def summarize_story(record):
    y=record['answer']
    out={'nll':float(record['loss'].sum()/record['targets'].sum())}
    good=record['pred']==y
    by=record['task']
    assert np.array_equal(by[::2],by[1::2])
    for i,k in enumerate(['usual','forward','reverse']):
        sel=by==i
        pairs=good[sel].reshape(-1,2).all(1)
        out[k]=dict(n=int(sel.sum()),acc=float(good[sel].mean()),pair=float(pairs.mean()),
                    nll=float(record['ans_loss'][sel].mean()))
    out['macro_pair']=float(np.mean([out[k]['pair'] for k in ['usual','forward','reverse']]))
    return out

def summarize_depot(r):
    y=r['answer'];good=r['pred']==y
    by=r['task'];pairs=good[::2]&good[1::2]
    assert np.all(by[1::2]==0) and np.all(by[::2]>0)
    out={'nll':float(r['loss'].sum()/r['targets'].sum())}
    for i,k in enumerate(['common','rare_default','rare_change','hard_default','hard_change']):
        sel=by==i
        if not sel.any():
            out[k]=dict(n=0,acc=None,nll=None,pair=None)
            continue
        out[k]=dict(n=int(sel.sum()),acc=float(good[sel].mean()),nll=float(r['ans_loss'][sel].mean()),
                    pair=float(pairs[by[::2]==i].mean()) if i else None)
    return out

def summarize_text(record):
    loss=record['loss']
    group=record['bucket']
    seen=record['seen']
    d={}
    for k,mask in [('all',group>=0),('freq',group<2),('tail',group>=2),('last5',group>=3),
                   ('last1',group>=4),('seen',seen),('new',~seen),
                   ('tail_seen',(group>=2)&seen),('tail_new',(group>=2)&~seen),
                   ('freq_seen',(group<2)&seen),('freq_new',(group<2)&~seen)]:
        if mask.any():
            d[k]=dict(n=int(mask.sum()),nll=float(loss[mask].mean(dtype=np.float64)))
    d['nll']=d['all']['nll']
    return d

def datasets(name,split,device,limit=0):
    folder=ROOT/name
    data=np.load(folder/(split+'.npy'))
    data=torch.tensor(data[:limit or None].astype(np.int64),device=device)
    groups=torch.tensor(np.load(folder/'groups.npy'),device=device)
    meta=None
    if name!='text' and json.load(open(folder/'manifest.json')).get('kind')!='text':
        meta=torch.tensor(np.load(folder/(split+'_meta.npy'))[:len(data)],device=device)
    return data,groups,meta

@torch.no_grad()
def evaluate(m,pack,batch,disable=(),output=None,analysis=False):
    m.eval()
    data,groups,meta=pack
    records={}
    for start in range(0,len(data),batch):
        row=data[start:start+batch]
        x,y=row[:,:-1],row[:,1:]
        with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16):
            pieces=m.predict(x,disable=disable)
            lp,post,ind=m.target(pieces,x,y,details=True)
            gate=pieces[1] if pieces[1] is not None else torch.ones_like(post)
        if meta is not None:
            valid=(y!=0)
            idx=torch.arange(len(x),device=x.device)
            task,pos=meta[start:start+batch,:2].T
            t=pos-1
            prob=m.distribution(pieces,x,t).squeeze(1)
            part=dict(loss=-(lp*valid).double().sum(1),targets=valid.sum(1),
                      task=task,answer=y[idx,t],ans_loss=-lp[idx,t],pred=prob.argmax(-1),
                      gate=gate[idx,t],post=post[idx,t],p_each=ind[idx,t].exp(),
                      maxprob=prob.amax(1))
        else:
            seen=(y[:,:,None]==x[:,None,:]).tril().any(-1)
            part=dict(loss=-lp,bucket=groups[y].byte(),seen=seen)
            if analysis:
                part.update(common_lp=ind[...,0],gate=gate,post=post)
                if pieces[1] is not None:
                    a=pieces[2]
                    part['peak']=a.amax(-1).transpose(1,2).half()
        for k,v in part.items():
            records.setdefault(k,[]).append(v)
    r={k:torch.cat(v).cpu().numpy() for k,v in records.items()}
    assert np.isfinite(r['loss']).all()
    if output:
        np.savez(output,**r)
    m.train()
    if meta is None:return summarize_text(r)
    return summarize_depot(r) if meta.shape[1]==7 else summarize_story(r)
