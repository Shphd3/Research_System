"""Train E04 on E03 dossiers, independent generated first hop, exact routed-load negatives."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from micro_panel import DONOR,E03,E03DATA,GROUPS,OUT,PREP,SEEDS,read_panel
from micro_network import TwoHop
from micro_score import autocast,pack,predict,summarize,take,tensors
from micro_model import QO_ARMS
from micro_spectra import Spectra
from micro_train import append_csv,balanced_indices,digest,loadmatched,make_writer,npz,order,tensor,torchsave,write_json


ARMS=GROUPS+('G1plain',)
STEPS=2000
BATCH=32
FORK=200
VIEWS=('orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit')


def rows_after(panel,start,count):
    return np.sort(np.concatenate([np.flatnonzero(panel['combo_id']==g)[start:start+count] for g in range(16)]))


def prefix_history(source,dest,step):
    for file in [source/'updates.csv',source/'curves.csv',*(source/'monitor').glob('*.csv')]:
        if not file.exists():continue
        rel=file.relative_to(source);target=dest/rel;tmp=target.with_suffix('.partial')
        with file.open(newline='') as inp,tmp.open('w',newline='') as out:
            reader=csv.DictReader(inp);writer=csv.DictWriter(out,fieldnames=reader.fieldnames);writer.writeheader()
            for row in reader:
                if int(row['step'])<=step:writer.writerow(row)
        tmp.replace(target)
    if dest!=source:
        for file in (source/'validation').glob('*.npz'):
            if int(file.stem.split('_')[-1])<=step:shutil.copy2(file,dest/'validation'/file.name)


def route_override(src,section,step,indices,seed,donor_train=None):
    if src is None:return None
    if section=='train':values=donor_train[step-1];scope='train'
    elif section.startswith('test/'):
        tag=section.split('/')[-1]
        with np.load(src/'predictions'/f'{tag}.npz') as z:values=z['route']
        scope='test'
    else:
        with np.load(src/'validation'/f'{section}_{step:04}.npz') as z:values=z['route']
        scope=section.split('_')[0]
    return loadmatched(values,indices,seed,scope)


def course_after_200(arm):
    if arm=='G1plain':return False
    decision=OUT/'course_decision.json'
    start=time.monotonic()
    while not decision.exists():
        if time.monotonic()-start>2400:raise TimeoutError(f'G1_17 has not committed {decision}')
        time.sleep(3)
    return json.loads(decision.read_text())['run_rescue_course']


def main(args):
    if not torch.cuda.is_available():raise RuntimeError('Formal E04 requires assigned accelerator')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dev=torch.device('cuda');arm=args.arm;seed=args.seed;path=OUT/f'{arm}_{seed}'
    for sub in ('monitor','validation','predictions'):(path/sub).mkdir(parents=True,exist_ok=True)
    if (path/'complete.json').exists():return
    base='G1' if arm=='G1plain' else arm
    src=OUT/f'{DONOR[arm]}_{seed}' if arm in DONOR else None
    if src and not (src/'complete.json').exists():raise ValueError(f'Finish donor {src}')
    donor_train=np.load(src/'train_routes.npz')['route'] if src else None
    meta=json.loads((PREP/'manifest.json').read_text())
    panels={(s,l,v):read_panel(s,l,v) for s,levels in [('train',['short','medium','full']),('val',['full'])] for l in levels for v in ('orig','key_edit')}
    train=panels['train','full','orig'];val=panels['val','full','orig'];n=len(train['lengths'])
    sequence=order(seed,n,STEPS,BATCH)
    fixed=balanced_indices(val,1);calibration=rows_after(val,0,16);vprobe=rows_after(val,16,32);tprobe=rows_after(train,0,8);confirm=rows_after(val,16,112)
    all_ids=tensor(np.stack([train['choices'][np.flatnonzero(train['family_id']==g)[0]] for g in range(4)]).flatten(),dev)
    model=TwoHop(base,seed).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,betas=(.9,.98),weight_decay=.01,fused=True)
    cfg=dict(arm=arm,base=base,seed=seed,steps=STEPS,batch=BATCH,full_vocabulary=151936,capacity=model.capacity(),device=torch.cuda.get_device_name(0),
      learning_rate=.0015,warmup=40,floor_ratio=.15,grad_clip=1.,bias_update=.001,lambda_orth=(.01 if base in QO_ARMS else 0),balance_loss=0,
      input_sha256=digest(PREP/'manifest.json'),source={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('micro_network.py'),
         Path(__file__).with_name('micro_score.py'),Path(__file__).with_name('micro_panel.py'),E03/'micro_model.py',E03/'micro_spectra.py']},
      order_sha256=hashlib.sha256(sequence.tobytes()).hexdigest(),train_orig_first=200,
      conditional_rescue='if G1 seed17 cal high orig/dual <.80, updates 201-450 6 sentences; 451-800 12; 801-2000 20. Half the 32 rows use key-edited training view. Native training-only cross-entropies L1.H0 fact binding (0.5), L2.H1 query anchor (0.5), L4.H2 gold-value positions (1.0); weights halved after step1200. G1plain no shortening, edits, or head labels.',
      shared_parameters='17,628,448 active incl shared full 151936-row tied embedding, L0-5 Producer, L6-9 Consumer (G1 independent all ten)',
      scoring='Full vocabulary FP32 top1 intermediate u. Four forced final answers, additional 16 and all-vocab y, independent same-batch FP32 candidate dot products. Gold u metric separately labeled.',
      calibration_rows=calibration.tolist(),validation_rows=vprobe.tolist(),final_validation=confirm.tolist(),fixed_monitors=fixed.tolist(),
      data_tokens='Prefix for both generated slots during teacher forcing counted once through final Answer: with true u. Two label tokens per dossier. All positions are unpadded.')
    write_json(path/'config.json',cfg)
    spectra=Spectra();writer=make_writer(path/'tensorboard')
    train_routes=np.zeros((STEPS,BATCH),np.int8);seen=np.zeros(n,bool);prefix=rare=start0=0
    policy=np.zeros((STEPS,BATCH,4),np.float32) if base=='G5gate' else None
    policy_bias=np.zeros((STEPS,4),np.float32) if base=='G5gate' else None
    resume=path/'resume.pt' 
    if arm=='G1plain' and not resume.exists():
        ckfile=OUT/f'G1_{seed}'/'fork_0200.pt'
        if not ckfile.exists():raise FileNotFoundError(ckfile)
        prefix_history(ckfile.parent,path,200)
    else:ckfile=resume
    if ckfile.exists():
        ck=torch.load(ckfile,map_location='cpu',weights_only=False)
        if ck['seed']!=seed or (ck['arm']!=arm and not (arm=='G1plain' and ck['arm']=='G1')):raise ValueError('Invalid lineage')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);start0=ck['step'];prefix=ck['prefix'];rare=ck['rare'];seen=ck['seen']
        spectra.first,spectra.previous=ck['first'],ck['previous'];train_routes[:start0]=ck['route']
        if policy is not None:
            policy[:start0]=ck['policy'];policy_bias[:start0]=ck['policy_bias']
        if ckfile==resume:prefix_history(path,path,start0)
        del ck
    else:
        for file in [path/'updates.csv',path/'curves.csv',*(path/'monitor').glob('*.csv')]:
            if file.exists():file.unlink()
    def save(step,dest):
        torchsave(dest,dict(arm=arm,seed=seed,model=model.state_dict(),opt=opt.state_dict(),step=step,prefix=prefix,rare=rare,
                            seen=seen,route=train_routes[:step],first=spectra.first,previous=spectra.previous,
            policy=policy[:step] if policy is not None else None,policy_bias=policy_bias[:step] if policy_bias is not None else None))
    def evaluate(section,split,ix,step):
        results=[]
        for view in ('orig','key_edit'):
            key=f'{section}_{view}';ov=route_override(src,key,step,ix,seed)
            result=predict(model,panels[split,'full',view],ix,meta,all_ids,dev,ov,gold_u=True)
            npz(path/'validation'/f'{key}_{step:04}.npz',**result)
            results.append(result)
        rows=summarize(*results,step,prefix,step*BATCH,rare,int(seen.sum()),section)
        append_csv(path/'curves.csv',rows)
        if writer:
            for row in rows:
                if row['family']==-1:
                    for m in ('u','orig','dual','y_true_u'):writer.add_scalar(f"{section}/{row['group']}_{m}",row[m],step)
        return {r['group']:r for r in rows if r['family']==-1}
    @torch.no_grad()
    def replay_gate(step):
        if base!='G5gate':return
        ix=vprobe[:16];row=take(val,ix);ids,pos=pack(row,meta,dev)
        family=tensor(row['family_id'],dev)
        def route_score(ids,pos,family):
            with autocast(dev):_,r,p,_=model.decode(ids,pos,family)
            return r.cpu().numpy(),p.cpu().numpy()
        model.train();tr,tp=route_score(ids,pos,family)
        model.eval();er,ep=route_score(ids,pos,family)
        rev,rp=route_score(ids.flip([0]),pos.flip([0]),family.flip([0]))
        npz(path/'monitor'/f'gate_replay_{step:04}.npz',row_id=ix,train_route=tr,train_prob=tp,eval_route=er,
            eval_prob=ep,reverse_route=rev[::-1],reverse_prob=rp[::-1],bias=model.load_bias.cpu().numpy())
    def geometry(step):
        rows=take(val,fixed);ids,pos=pack(rows,meta,dev)
        batch=dict(ids=ids,lens=pos[:,0]+1,family=tensor(rows['family_id'],dev),choices=tensor(rows['choices'],dev),
                   evidence=tensor(rows['evidence_pos'],dev),row_id=tensor(fixed,dev))
        over=route_override(src,'geometry',step,fixed,seed)
        if over is not None:over=tensor(over,dev)
        model.eval()
        with torch.no_grad(),autocast(dev):_,route,_,_=model.decode(ids,pos,batch['family'],over)
        npz(path/'validation'/f'geometry_{step:04}.npz',route=route.cpu().numpy(),row_id=fixed)
        for kind,records in spectra.record(model,batch,step,STEPS,over).items():
            fields=None
            if kind=='cache' and records:
                extra=['previous_step','cosine_previous','angle_previous','overlap8_previous','overlap8_initial']
                fields=[k for k in records[0] if k not in extra]+extra
            append_csv(path/'monitor'/f'{kind}.csv',records,fields)
    if start0==0:
        geometry(0);replay_gate(0);evaluate('val','val',vprobe,0);evaluate('train','train',tprobe,0)
    fallback=False
    print('start',arm,seed,'from',start0,'active',cfg['capacity']['active'],flush=True)
    for step in range(start0+1,STEPS+1):
        if step==201 or (step==start0+1 and step>200):fallback=course_after_200(arm)
        level='short' if fallback and step<=450 else 'medium' if fallback and step<=800 else 'full'
        ix=sequence[step-1];control=route_override(src,'train',step,ix,seed,donor_train)
        model.train();rows=take(panels['train',level,'orig'],ix,panels['train',level,'key_edit'] if fallback else None,
                                np.random.default_rng(seed+step*10007).permutation(BATCH)<BATCH//2 if fallback else None)
        ids,pos=pack(rows,meta,dev,rows['u_ids']);kind=tensor(rows['family_id'],dev);sup=tensors(rows,pos,dev) if fallback else None
        override=tensor(control,dev) if control is not None else None
        opt.zero_grad(set_to_none=True);lr=.0015*min(1,step/40)*(.15+.85*(1+math.cos(math.pi*max(0,step-40)/(STEPS-40)))/2)
        for pg in opt.param_groups:pg['lr']=lr
        with autocast(dev):feat,r,prob,aux=model.decode(ids,pos,kind,override,sup)
        u,y=model.project(feat).unbind(1);lu=F.cross_entropy(u,tensor(rows['u_ids'],dev));ly=F.cross_entropy(y,tensor(rows['answer_ids'],dev))
        lm=(lu+ly)/2
        orth=model.overlap_loss(r) if base in QO_ARMS else lm.new_zeros(())
        weights={'fact_binding':.5,'query_anchor':.5,'gold_evidence':1.}
        auxfac=(1. if step<=1200 else .5)
        total=lm+cfg['lambda_orth']*orth+sum(weights[k]*auxfac*v for k,v in aux.items())
        total.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if policy is not None:
            policy[step-1]=prob.detach().cpu().numpy();policy_bias[step-1]=model.load_bias.detach().cpu().numpy()
        opt.step();model.update_bias(r);actual=r.detach().cpu().numpy();train_routes[step-1]=actual
        tokens=int((pos[:,-1]+1).sum());prefix+=tokens;rare_rows=ix[rows['frequency']==1];rare+=len(rare_rows);seen[rare_rows]=True
        load=np.bincount(actual,minlength=4);proportions=load[load>0]/BATCH
        row=dict(step=step,inputs=prefix,inputs_update=tokens,targets=2*step*BATCH,rare=rare,unique_rare=int(seen.sum()),stage=level,fallback=int(fallback),
                 lm=float(lm),u_loss=float(lu),y_loss=float(ly),total=float(total),grad_norm=float(grad),lr=lr,orth_raw=float(orth),
                 entropy=float(-(proportions*np.log2(proportions)).sum()),**{k:float(aux[k]) if k in aux else 0. for k in weights},
                 aux_weight=auxfac if fallback else 0.,**{f'load{k}':v for k,v in enumerate(load)},**{f'bias{k}':float(v) for k,v in enumerate(model.load_bias)})
        append_csv(path/'updates.csv',[row])
        if writer:
            for name in ('lm','u_loss','y_loss','total','grad_norm','lr','orth_raw','fact_binding','query_anchor','gold_evidence','entropy'):
                writer.add_scalar('updates/'+name,row[name],step)
            for name in ('lm','total','u_loss','y_loss'):writer.add_scalar('tokens/'+name,row[name],2*step*BATCH)
            writer.add_scalar('progress/tokens_seen',prefix,step);writer.add_scalar('progress/optimizer_step',step,2*step*BATCH)
        if step%25==0:geometry(step)
        if step%50==0:
            replay_gate(step)
            v=evaluate('val','val',vprobe,step)
            print('val',step,'high u/y/dual',*[round(v['high'][x],3) for x in ('u','orig','dual')],'rare dual',round(v['rare']['dual'],3),flush=True)
        if step%100==0:evaluate('train','train',tprobe,step)
        if step==200 and arm=='G1' and seed==17:
            c=evaluate('cal','val',calibration,step)['high']
            write_json(OUT/'course_decision.json',dict(step=200,arm=arm,seed=seed,n=c['n'],orig=c['orig'],dual=c['dual'],
                 run_rescue_course=(min(c['orig'],c['dual'])<.8),rule='High16 calibration original accuracy and paired orig/key dual both >=0.80; else invoke same training curriculum for all main arms.'))
        if step==200 and arm=='G1':save(step,path/'fork_0200.pt')
        if step%250==0:
            save(step,resume)
            if writer:writer.flush()
    torchsave(path/'model.pt',model.state_dict());npz(path/'train_routes.npz',route=train_routes)
    if policy is not None:
        assert np.array_equal((policy+policy_bias[:,None]).argmax(-1),train_routes)
        npz(path/'gate_policy.npz',prob=policy,pre_bias=policy_bias,route=train_routes,row_ids=sequence)
    evaluate('confirm','val',confirm,STEPS)
    if writer:writer.flush();writer.close()
    results=[];scores=[]
    for distance in (0,128,256):
        views={}
        for variant in VIEWS:
            tag=f'{variant}_{distance}';dest=path/'predictions'/f'{tag}.npz'
            p=read_panel('test',variant=variant,distance=distance);ix=np.arange(len(p['lengths']))
            over=route_override(src,'test/'+tag,STEPS,ix,seed)
            out=predict(model,p,ix,meta,all_ids,dev,over,gold_u=distance==0 and variant in ('orig','key_edit'))
            npz(dest,**out);views[variant]=out
        for name,orig,other in [('key','orig','key_edit'),('ordinary_irrel','orig','irrel_edit'),('exact_irrel','matched_ctrl_orig','matched_ctrl_edit')]:
            scores.extend(summarize(views[orig],views[other],STEPS,prefix,STEPS*BATCH,rare,int(seen.sum()),f'{name}_{distance}'))
    if (path/'test_summary.csv').exists():(path/'test_summary.csv').unlink()
    append_csv(path/'test_summary.csv',scores)
    write_json(path/'complete.json',dict(arm=arm,seed=seed,steps=STEPS,examples=STEPS*BATCH,targets=2*STEPS*BATCH,
            input_tokens=prefix,rare=rare,unique_rare=int(seen.sum()),checkpoint_sha256=digest(path/'model.pt'),
            confirm_hash=digest(path/'validation'/f'confirm_orig_{STEPS:04}.npz'),capacity=cfg['capacity'],
            extra_supervision=course_after_200(arm),donor=DONOR.get(arm),views=15))
    print('complete',path,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=ARMS,required=True);parser.add_argument('--seed',type=int,choices=SEEDS,required=True)
    main(parser.parse_args())
