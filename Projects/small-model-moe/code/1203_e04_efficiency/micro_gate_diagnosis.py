"""Frozen, label-free bias-only feasibility. Uses train and historical validation exclusively."""
import argparse,json,os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from micro_panel import ROOT,PREP,SEEDS,read_panel
from micro_score import predict
from micro_network import TwoHop
from micro_gate_policy import OUT,reference_rows,collect,update_policy,calibrate,hbits,matched_by_batch
from micro_train import tensor,npz,write_json,digest


class ForcedOldGate(TwoHop):
    def classify_route(self,feat,family,override,step,steps,generator):
        natural,amp,p,raw=super().classify_route(feat,family,override,step,steps,generator)
        return (natural if override is None else override),amp,p,raw


@torch.inference_mode()
def distribution(model,feat,dev):
    with torch.autocast(dev.type,dtype=torch.bfloat16):
        lin=model.route_in(feat);hidden=lin.tanh();raw=model.route_out(hidden).float();prob=raw.softmax(-1)
    def cpu(x):return x.float().cpu().numpy()
    return {'features':cpu(feat),'gate_hidden':cpu(hidden),'unbiased_logits':cpu(raw),'prob':cpu(prob),'preactivation':cpu(lin)}


def examine(x):
    p=x['prob'];_,counts=np.unique(p,axis=0,return_counts=True);major=max(counts)/len(p)
    upper=np.array([major,(1-major)/3,(1-major)/3,(1-major)/3]) if major>.25 else np.full(4,.25)
    upper=upper[upper>0]
    return dict(n=len(p),unique_input_rows=len(np.unique(x['features'],axis=0)),unique_hidden8=len(np.unique(x['gate_hidden'],axis=0)),
                unique_logits=len(np.unique(x['unbiased_logits'],axis=0)),unique_prob4=len(counts),max_identical_probability_count=int(max(counts)),
                deterministic_bias_entropy_upper=float(-(upper*np.log2(upper)).sum()),hidden_abs_ge_995=float((np.abs(x['gate_hidden'])>=.995).mean()),
                mean_abs_pre=float(np.abs(x['preactivation']).mean()),max_abs_pre=float(np.abs(x['preactivation']).max()))


def rows_metrics(a,b):
    out=[];fam=a['family'];freq=a['freq'];r=a['route'];h=a['pred']==a['gold'];k=b['pred']==b['gold'];global_dual=(a['vocab_pred']==a['answer_ids'])&(b['vocab_pred']==b['answer_ids'])
    cf=np.stack([np.stack([np.bincount(r[(fam==f)&(freq==band)],minlength=4)/np.sum((fam==f)&(freq==band)) for f in range(4)]) for band in [16,1]])
    cross=cf[0]@cf[1].T;within=cross.diagonal();between=(cross.sum(1)-within)/3
    for f in (-1,0,1,2,3):
        for group,level in [('all',None),('high',16),('rare',1)]:
            subset=(np.ones(len(r),bool) if f<0 else fam==f)&(np.ones(len(r),bool) if level is None else freq==level)
            rr=r[subset];load=np.bincount(rr,minlength=4)
            out.append(dict(family=f,group=group,n=int(subset.sum()),orig=h[subset].mean(),dual=(h&k)[subset].mean(),full_vocab_dual=global_dual[subset].mean(),
                u=(a['u_pred'][subset]==a['u_gold'][subset]).mean(),entropy_bits=hbits(rr),rule_selectivity=float((within-between).mean() if f<0 else (within-between)[f]),
                **{f'leaf{i}':int(n) for i,n in enumerate(load)}))
    return out


def run(seed,device,threads,profile_only=False):
    dev=torch.device(device);torch.set_num_threads(threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    folder=OUT/f'fixed_bias_{device}_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').is_file():return
    old=ROOT/f'results/micro_pilot/G5gatebind_{seed}';meta=json.loads((PREP/'manifest.json').read_text());m=ForcedOldGate('G5gate',seed).to(dev).eval()
    m.load_state_dict(torch.load(old/'model.pt',map_location=dev,weights_only=True));train=read_panel('train');val={v:read_panel('val',variant=v) for v in ('orig','key_edit')}
    fi,ci=reference_rows(len(train['lengths']),seed);ix=np.arange(len(val['orig']['lengths']))
    banks={};info=[];ref_file=folder/'policy_and_indices.npz'
    if ref_file.exists():
        with np.load(ref_file) as z:banks={s:{k:z[s+'_'+k] for k in ('features','gate_hidden','unbiased_logits','prob','preactivation')} for s in ('fit','check','orig','key_edit')}
    else:
        for key,p,idx in [('fit',train,fi),('check',train,ci),('orig',val['orig'],ix),('key_edit',val['key_edit'],ix)]:
            banks[key]=distribution(m,collect(m,p,idx,meta,dev),dev)
        npz(ref_file,train_fit_row=fi,train_check_row=ci,validation_row=ix,**{s+'_'+name:v for s,val in banks.items() for name,v in val.items()})
    for key,distribution_ in banks.items():info.append(dict(scope=key,**examine(distribution_)))
    pd.DataFrame(info).to_csv(folder/'representation.csv',index=False)
    bias=m.load_bias.detach().cpu().numpy();(rate,newbias,ce),props=calibrate(banks['fit']['prob'],banks['check']['prob'],bias)
    write_json(folder/'bias_calibration.json',dict(seed=seed,ordinary_bias=bias.tolist(),fitted_bias=newbias.tolist(),calibrated_rate=rate,reference_entropies=props,
               fit_rows=len(fi),check_rows=len(ci),overlap=len(np.intersect1d(fi,ci)),source_checkpoint=digest(old/'model.pt'),validation_not_used_to_fit=True))
    quick={}
    for v in ('orig','key_edit'):
        quick[v]={tag:hbits(update_policy(banks[v]['prob'],b)) for tag,b in [('fixed',bias),('train_calibrated',newbias)]}
    write_json(folder/'policy_gate.json',dict(seed=seed,device=device,bias_only_qualified=quick['orig']['train_calibrated']>1.5,panel='historical validation',entropy=quick))
    print(seed,info[2],quick,flush=True)
    if profile_only:return
    classes=tensor(np.stack([train['choices'][np.flatnonzero(train['family_id']==f)[0]] for f in range(4)]).ravel(),dev);results=[]
    for mode,b,mixed in [('original',bias,False),('bias_only',newbias,False),('bias_only_random',newbias,True)]:
        views={}
        for key,p in val.items():
            pred=update_policy(banks[key]['prob'],b);routes=matched_by_batch(pred,ix,seed,'frozen_bias_validation',96) if mixed else pred
            views[key]=predict(m,p,ix,meta,classes,dev,routes,gold_u=False)
            assert np.array_equal(views[key]['route'],routes)
            npz(folder/f'{mode}_{key}.npz',**views[key])
        results.extend(dict(seed=seed,mode=mode,**row) for row in rows_metrics(views['orig'],views['key_edit']))
    pd.DataFrame(results).to_csv(folder/'scores.csv',index=False)
    write_json(folder/'complete.json',dict(seed=seed,device=device,profile_sha256=digest(ref_file),scores_sha256=digest(folder/'scores.csv'),modes=['original','bias_only','bias_only_random'],fresh_blind_opened=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--threads',type=int,default=2);p.add_argument('--profile-only',action='store_true');args=p.parse_args()
    for seed in ([args.seed] if args.seed else SEEDS):run(seed,args.device,args.threads,args.profile_only)
