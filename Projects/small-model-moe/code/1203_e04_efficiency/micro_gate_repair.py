"""Supplementary G5/G6 repair. All scoring/selection here uses historical train and validation only."""
import argparse,hashlib,json,math,os
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from micro_panel import ROOT,PREP,SEEDS,read_panel
from micro_bind_data import BIND
from micro_bind_run import source_level,edited
from micro_binding import BindingTeacher,WEIGHTS,schedule
from micro_score import pack,take,tensors,predict,autocast
from micro_network import TwoHop
from micro_gate_policy import NormalGate,OUT,collect,reference_rows,matched_by_batch,hbits
from micro_gate_diagnosis import rows_metrics
from micro_results import bci
from micro_train import order,tensor,digest,write_json,npz,torchsave,make_writer,append_csv
from micro_run import rows_after

STEPS=2000
TRAIN_BATCH=32
SCORE_BATCH=96
ARMS=('G5gate','G6gate')
REF_FIT=256
REF_CHECK=128


def emit_snapshot(model,val,ix,meta,classes,path,step,seed,source):
    bank={};model.eval();device=model.load_bias.device
    for view,p in val.items():
        override=None
        if source:
            with np.load(source/'validation'/f'{step:04}_{view}.npz') as x:
                assert np.array_equal(x['row_id'],ix)
                override=matched_by_batch(x['route'],ix,seed,'gate_norm_validation',SCORE_BATCH)
        pred=predict(model,p,ix,meta,classes,device,override,gold_u=False,bs=SCORE_BATCH);bank[view]=pred
        if override is not None:assert np.array_equal(pred['route'],override)
        npz(path/'validation'/f'{step:04}_{view}.npz',**pred)
    score=rows_metrics(bank['orig'],bank['key_edit']);append_csv(path/'curves.csv',[dict(step=step,**x) for x in score]);return score


def train(arm,seed):
    if not torch.cuda.is_available():raise RuntimeError('One parent-designated GPU required')
    src=OUT/f'G5gate_{seed}' if arm=='G6gate' else None
    if src and not (src/'complete.json').exists():raise RuntimeError('Train the matched deterministic gate donor first')
    triggers=list(OUT.glob('fixed_bias_*/policy_gate.json'))
    if not any(not json.loads(f.read_text())['bias_only_qualified'] for f in triggers):raise RuntimeError('Frozen validation bias-only failure has not been certified')
    path=OUT/f'{arm}_{seed}';(path/'validation').mkdir(parents=True,exist_ok=True);(path/'reference').mkdir(exist_ok=True)
    if (path/'complete.json').is_file():return
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dev=torch.device('cuda');meta=json.loads((PREP/'manifest.json').read_text())
    panels={(l,v):source_level(l,v) for l in ('minimal','short','medium','full') for v in ('orig','key_edit')}
    tr=panels['full','orig'];vals={v:read_panel('val',variant=v) for v in ('orig','key_edit')}
    n=len(tr['lengths']);rfit,rcheck=reference_rows(n,seed,REF_FIT,REF_CHECK);rdf=np.r_[rfit,rcheck];assert len(np.unique(rdf))==len(rdf)
    validation=rows_after(vals['orig'],16,32);final_ix=np.arange(len(vals['orig']['lengths']))
    seq=order(seed,n,STEPS,TRAIN_BATCH);classes=tensor(np.stack([tr['choices'][np.flatnonzero(tr['family_id']==f)[0]] for f in range(4)]).ravel(),dev)
    model=NormalGate(arm,seed).to(dev);teach=BindingTeacher(model,np.unique(tr['binding_labels'][:,:,[0,2]]))
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,betas=(.9,.98),weight_decay=.01,fused=True)
    cfg=dict(arm=arm,seed=seed,steps=STEPS,batch=TRAIN_BATCH,device=torch.cuda.get_device_name(),capacity=model.capacity(),data_sha=digest(BIND/'manifest.json'),order_sha256=hashlib.sha256(seq.tobytes()).hexdigest(),
                original_checkpoint_recipe='identical initialization, LM/typed binding curriculum/orth/optimizer/sequence and first generation position as G5gatebind/G6gatebind; untouched original readout gain',
                transfer='no family labels in the route; LayerNorm then per-feature train-reference normalization, std floor .018, clamp at 8, 8 tanh units and FP32 softmax. Deterministic top1(p+b) in training and eval, STE through selected unbiased p. No learned parameters added, no balancing loss.',
                extra_reference='Every 50 updates include 256 + 128 label-free original training prefixes; statistics from first 256. Trials use 120 repeated 32-row sign-feedback selection batches for each of five rates, pick first held-out reference entropy >1.75 or highest. Count all extra prefixes separately in both arms. No training data labels used for reference selection.',
                confirm='Only original validation 2048, viewed previously by original experiment; no fresh blind test. Exact random leaf counts in each training and validation forward batch.',
                fit_rows=rfit.tolist(),held_out_reference_rows=rcheck.tolist(),orth=.01,extra_bias_trainable_parameters=0,
                source={name:digest(Path(__file__).with_name(name)) for name in ('micro_gate_repair.py','micro_gate_policy.py','micro_gate_diagnosis.py','micro_bind_run.py','micro_binding.py')})
    write_json(path/'config.json',cfg);writer=make_writer(path/'tensorboard');state=path/'resume.pt'
    route_hist=np.empty((STEPS,TRAIN_BATCH),np.int8);hist_prob=np.zeros((STEPS,TRAIN_BATCH,4),np.float32);hist_bias=np.zeros((STEPS,4),np.float32)
    donor=np.load(src/'training_routes.npz')['route'] if src else None;seen=np.zeros(n,bool);prefix=rare=extra=refs=0;start=0
    if state.exists():
        s=torch.load(state,map_location='cpu',weights_only=False);model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);start=s['step'];seen=s['seen'];prefix,rare,extra,refs=s['counts'];
        for a,k in [(route_hist,'route'),(hist_prob,'prob'),(hist_bias,'bias')]:a[:start]=s[k]
        for file in (path/'updates.csv',path/'curves.csv',path/'references.csv'):
            if file.exists():
                frame=pd.read_csv(file);frame[frame.step<=start].to_csv(file,index=False)
    def check(step):
        nonlocal refs
        model.eval();x=collect(model,tr,rdf,meta,dev)
        fitlog=model.refit(x[:REF_FIT],x[REF_FIT:]);refs+=int(tr['lengths'][rdf].sum())+len(meta['bridge'])*len(rdf)
        npz(path/'reference'/f'{step:04}.npz',rows=rdf,mean=model.reference_mean.cpu().numpy(),invstd=model.reference_invstd.cpu().numpy(),
            bias=model.load_bias.cpu().numpy(),rate=np.array(float(model.gate_bias_rate)),prob=model.policy(x).detach().cpu().numpy())
        with torch.no_grad():
            witness=x[-16:];model.train();p=model.policy(witness);a=(p+model.load_bias).argmax(-1);model.eval();q=model.policy(witness.flip([0])).flip([0]);b=(q+model.load_bias).argmax(-1)
            assert torch.equal(p,q) and torch.equal(a,b)
        append_csv(path/'references.csv',[dict(step=step,cumulative_reference_prefix_tokens=refs,rate=fitlog['rate'],before_bits=fitlog['before_bits'],after_bits=fitlog['after_bits'],
                   fit_unique=fitlog['fit_policy_unique'],check_unique=fitlog['check_policy_unique'],train_eval_reverse_disagreements=int((a!=b).sum()))]);
        return emit_snapshot(model,vals,final_ix if step==STEPS else validation,meta,classes,path,step,seed,src)
    if not start:check(0)
    for step in range(start+1,STEPS+1):
        model.train();level,mix,w=schedule(step);ix=seq[step-1];b=edited(panels[level,'orig'],panels[level,'key_edit'],ix,step,seed)
        x,pos=pack(b,meta,dev,b['u_ids']);f=tensor(b['family_id'],dev);s=tensors(b,pos,dev)
        sup=dict(binding_labels=tensor(b['binding_labels'],dev),query_lex=tensor(np.stack([b['person_token'],b['u_ids']],axis=1),dev),query_type=torch.stack([2*f,2*f+1],1))
        override=tensor(matched_by_batch(donor[step-1],ix,seed,'train',TRAIN_BATCH),dev) if src else None
        lr=.0015*min(1,step/40)*(.15+.85*(1+math.cos(math.pi*max(0,step-40)/(STEPS-40)))/2)
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True)
        if w>0:teach.prepare(x,pos,s,sup,mix)
        try:
            with autocast(dev):z,r,prob,structural=model.decode(x,pos,f,override=override,annotations=s if w>0 else None)
        finally:teach.remove()
        logits=model.project(z);lu=F.cross_entropy(logits[:,0],tensor(b['u_ids'],dev));ly=F.cross_entropy(logits[:,1],tensor(b['answer_ids'],dev));lm=(lu+ly)/2
        signals={**teach.signals,**structural} if w>0 else {};orth=model.overlap_loss(r);loss=lm+w*sum(WEIGHTS.get(k,0)*v for k,v in signals.items())+.01*orth
        route_hist[step-1]=r.detach().cpu().numpy();hist_prob[step-1]=prob.detach().cpu().numpy();hist_bias[step-1]=model.load_bias.cpu().numpy()
        loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();model.update_bias(r)
        prefix+=int((pos[:,-1]+1).sum());rr=ix[b['frequency']==1];rare+=len(rr);seen[rr]=1;extra+=(4*int((b['bindings'][:,:,0]>=0).sum())+6*TRAIN_BATCH) if w else 0
        append_csv(path/'updates.csv',[dict(step=step,inputs=prefix,rare=rare,unique_rare=int(seen.sum()),labelled_targets=2*step*TRAIN_BATCH,extra_labels=extra,reference_tokens=refs,
                lm=float(lm),u=float(lu),y=float(ly),total=float(loss),grad_norm=float(gn),orth=float(orth),**{f'leaf{j}':int(c) for j,c in enumerate(np.bincount(route_hist[step-1],minlength=4))})])
        if writer:writer.add_scalar('updates/lm',float(lm),step);writer.add_scalar('updates/grad_norm',float(gn),step)
        if step%50==0:
            rows=check(step);a=next(v for v in rows if v['group']=='all' and v['family']==-1);print(arm,seed,step,round(a['entropy_bits'],3),round(a['dual'],4),flush=True)
        if step%250==0:torchsave(state,dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),counts=(prefix,rare,extra,refs),seen=seen,route=route_hist[:step],prob=hist_prob[:step],bias=hist_bias[:step]))
    if not src:assert np.array_equal((hist_prob+hist_bias[:,None]).argmax(-1),route_hist)
    else:assert all(np.array_equal(np.bincount(a,minlength=4),np.bincount(b,minlength=4)) for a,b in zip(donor,route_hist))
    npz(path/'training_routes.npz',route=route_hist,prob=hist_prob,bias=hist_bias,rows=seq);torchsave(path/'model.pt',model.state_dict())
    if writer:writer.close()
    curves=pd.read_csv(path/'curves.csv')
    final=curves[(curves.step==STEPS)&(curves.group=='all')&(curves.family==-1)].iloc[-1]
    write_json(path/'complete.json',dict(arm=arm,seed=seed,steps=STEPS,extra_reference_tokens=refs,entity_tokens=prefix,extra_role_labels=extra,rare=rare,unique=int(seen.sum()),
            valid_orig=final.orig,valid_dual=final.dual,valid_entropy=final.entropy_bits,matched_donor=src.name if src else None,weights_sha256=digest(path/'model.pt'),fresh_blind_access=False))


def summarize_all():
    dfs=[];cert=[];orig=[]
    for arm in ARMS:
        for s in SEEDS:
            p=OUT/f'{arm}_{s}';x=json.loads((p/'complete.json').read_text());cert.append(x)
            t=pd.read_csv(p/'curves.csv');dfs.append(t.assign(arm=arm,seed=s))
    for s in SEEDS:
        p=next((p for p in [OUT/f'fixed_bias_cuda_{s}',OUT/f'fixed_bias_cpu_{s}'] if (p/'complete.json').is_file()),None)
        if p:orig.append(pd.read_csv(p/'scores.csv'))
    c=pd.concat(dfs);c.to_csv(OUT/'validation_curves.csv',index=False);pd.DataFrame(cert).to_csv(OUT/'repair_acceptance.csv',index=False)
    rows=[]
    if orig:pd.concat(orig).to_csv(OUT/'fixed_bias_scores.csv',index=False)
    for (step,g),v in c[c.family>=0].groupby(['step','group']):
        a=v[v.arm=='G5gate'].set_index(['seed','family']).sort_index();b=v[v.arm=='G6gate'].set_index(['seed','family']).sort_index()
        for key in ('orig','dual','full_vocab_dual','rule_selectivity'):
            for name,values in [('G5',a[key]),('G6',b[key]),('G5-G6',a[key]-b[key])]:
                m,lo,hi=bci(values.to_numpy().reshape(3,4));rows.append(dict(step=step,group=g,arm=name,metric=key,mean=m,lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(OUT/'paired_ci.csv',index=False)
    print('six training conditions verified')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--aggregate',action='store_true');a=p.parse_args()
    if a.aggregate:summarize_all()
    elif a.arm and a.seed:train(a.arm,a.seed)
    else:p.error('Supply --arm and --seed or --aggregate')
