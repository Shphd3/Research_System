"""A separately registered two-thousand-step pilot; all formal scores use the native decoder."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from micro_panel import ROOT,PREP,E03,read_panel,save_rows
from micro_bind_data import BIND,produce
from data_generate import Codec
from data_panel import load_text
from micro_network import TwoHop
from micro_binding import BindingTeacher,WEIGHTS,schedule
from micro_run import rows_after,VIEWS,route_override
from micro_panel import GROUPS,DONOR
from micro_model import QO_ARMS
from micro_train import loadmatched
from micro_score import autocast,pack,predict,summarize,take,tensors
from micro_spectra import Spectra
from micro_train import append_csv,balanced_indices,digest,make_writer,npz,order,tensor,torchsave,write_json

RESULT=ROOT/'results/micro_pilot'
STEPS=2000
BATCH=32


def source_level(level,variant):
    if level=='minimal':
        p=read_panel('train')
        with np.load(BIND/f'{level}_{variant}.npz') as z:p.update(dict(z))
    else:p=read_panel('train',level,variant)
    with np.load(BIND/f'labels_{level}_{variant}.npz') as z:p.update(dict(z))
    return p


def subset_minimal(base,rows,meta):
    p=read_panel('val');docs=load_text('val');codec=Codec()
    sel={k:v[rows] for k,v in p.items()}
    data=[produce(docs[i],'orig','minimal',codec)[0] for i in rows]
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'val.npz';save_rows(file,data,meta['pad'])
        with np.load(file) as z:sel.update(dict(z))
    return sel


def edited(orig,key,ix,step,seed):
    choose=np.random.default_rng(seed+step*10007).permutation(len(ix))<len(ix)//2
    row=take(orig,ix,key,choose)
    row['binding_labels'][choose]=key['binding_labels'][ix[choose]]
    return row


@torch.no_grad()
def forced_pointer_score(model,panel,ix,meta,device,override=None):
    model.eval();results=[]
    for j in range(0,len(ix),64):
        sel=ix[j:j+64];b=take(panel,sel);family=tensor(b['family_id'],device)
        assigned=tensor(override[j:j+len(sel)],device) if override is not None else None
        def forward(generated=None,prepared=None):
            ids,pos=pack(b,meta,device,generated);ev=tensor(b['evidence_pos'],device)[:,:pos.size(1)]
            row=torch.arange(len(sel),device=device)[:,None]
            def collect(module,args,out):
                cache['v']=out.view(len(sel),ids.size(1),3,4,64)[:,:,2,2]
            def inject(module,args):
                x=args[0].clone();x[row,pos,128:192]=cache['v'][row,ev];return (x,)
            cache={};a=model.layers[4].qkv.register_forward_hook(collect);c=model.layers[4].o.register_forward_pre_hook(inject)
            try:
                with autocast(device):z,rt,_,_=model.decode(ids,pos,family,assigned,prepared_route=prepared)
            finally:a.remove();c.remove()
            return model.project(z[:,-1]),rt
        ul,r=forward();u=ul.argmax(-1).cpu().numpy();yl,_=forward(u,r);y=yl.gather(1,tensor(b['choices'],device)).argmax(-1).cpu().numpy()
        route=r.cpu().numpy()
        for i in range(len(b['u_ids'])):results.append([int(sel[i]),int(u[i]),int(y[i]),int(u[i]==b['u_ids'][i]),int(y[i]==b['labels'][i]),int(route[i])])
    return np.array(results,np.int32)


def run(seed,arm):
    if not torch.cuda.is_available():raise RuntimeError('Formal pilot uses assigned GPU')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dev=torch.device('cuda');path=RESULT/f'{arm}bind_{seed}'
    for part in ('monitor','validation','predictions'):(path/part).mkdir(parents=True,exist_ok=True)
    if (path/'complete.json').is_file():return
    if not (BIND/'manifest.json').is_file():raise RuntimeError('Training binding labels not yet prepared')
    pilot=RESULT/'G2bind_17'/'complete.json'
    if (arm,seed)!=('G2',17) and not (pilot.exists() and json.loads(pilot.read_text())['gate']):raise ValueError('Independent pilot dual retrieval gate must pass')
    src=RESULT/f'{DONOR[arm]}bind_{seed}' if arm in DONOR else None
    if src and not (src/'complete.json').is_file():raise ValueError(f'Load donor missing {src}')
    donor_train=np.load(src/'train_routes.npz')['route'] if src else None
    route_history=np.zeros((STEPS,BATCH),np.int8)
    policy=np.zeros((STEPS,BATCH,4),np.float32) if arm=='G5gate' else None
    bias_log=np.zeros((STEPS,4),np.float32) if arm=='G5gate' else None
    meta=json.loads((PREP/'manifest.json').read_text())
    course={(l,v):source_level(l,v) for l in ('minimal','short','medium','full') for v in ('orig','key_edit')}
    train=course['full','orig'];valid={v:read_panel('val',variant=v) for v in ('orig','key_edit')}
    validx=rows_after(valid['orig'],16,32);confirm=rows_after(valid['orig'],16,112);fixed=balanced_indices(valid['orig'],1)
    local_ix=rows_after(valid['orig'],16,8);short=subset_minimal(valid['orig'],local_ix,meta)
    allids=tensor(np.stack([train['choices'][np.flatnonzero(train['family_id']==g)[0]] for g in range(4)]).ravel(),dev)
    keys=np.unique(train['binding_labels'][:,:,[0,2]])
    sequence=order(seed,len(train['lengths']),STEPS,BATCH);seen=np.zeros(len(train['lengths']),bool)
    model=TwoHop(arm,seed).to(dev);teacher=BindingTeacher(model,keys)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,betas=(.9,.98),weight_decay=.01,fused=True)
    writer=make_writer(path/'tensorboard');prefix=rare=extra_total=0;start=0
    spectra=Spectra()
    cfg=dict(arm=arm+'bind',seed=seed,steps=STEPS,batch=BATCH,architecture='native '+arm,load_donor=DONOR.get(arm),orth=.01 if arm in QO_ARMS else 0.,a0_bias_rate=.001,capacity=model.capacity(),device=torch.cuda.get_device_name(),
        dataset=digest(BIND/'manifest.json'),implementation={q.name:digest(q) for q in [Path(__file__),Path(__file__).with_name('micro_binding.py'),Path(__file__).with_name('micro_network.py'),E03/'micro_model.py']},
        retrieval='deploy unchanged decoder from unrevealed original text, full vocabulary u, self-fed y; no teacher or span/identity access at inference',
        lexical_targets=teacher.ids.cpu().tolist(),native='L1.H0 and L2.H1 native owner value; H2 in L4 types first/second hop and rule + canonical lexical owner; actual V writes the visible value',
        objective_weights=WEIGHTS,steering='Q/K/V teacher mixture 0.90 through step100, linear to 0.45 at 500, zero from1000. All auxiliary losses decay 1500-1850 and zero after1850.',
        curriculum='2 sentences through250, 6 through500, 12 through800, original20 through2000. Second respectively clause always presents both values. Key-edited half each batch.',
        local_positive='separate 128 original validation texts; forced-pointer diagnostic replaces just the L4.H2 value read with its exact gold source during both generated stages. Official test always native.')
    write_json(path/'config.json',cfg)
    save=path/'resume.pt'
    if save.exists():
        ck=torch.load(save,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['weights']);optimizer.load_state_dict(ck['opt']);start=ck['step'];prefix=ck['prefix'];rare=ck['rare'];extra_total=ck['extra'];seen=ck['seen']
        spectra.previous=ck['previous'];spectra.first=ck['first']
        if 'route_history' in ck:route_history[:start]=ck['route_history']
        if arm=='G5gate':
            policy[:start]=ck['policy'];bias_log[:start]=ck['bias_log']
        from micro_run import prefix_history
        prefix_history(path,path,start)
    def check(scope,byview,ids,step):
        results={}
        for v,p in byview.items():
            ov=route_override(src,scope+'_'+v,step,ids,seed)
            results[v]=predict(model,p,ids,meta,allids,dev,ov,gold_u=True)
            npz(path/'validation'/f'{scope}_{v}_{step:04}.npz',**results[v])
        scores=summarize(results['orig'],results.get('key_edit',results['orig']),step,prefix,step*BATCH,rare,int(seen.sum()),scope)
        append_csv(path/'curves.csv',scores)
        return {a['group']:a for a in scores if a['family']==-1}
    def monitor(step):
        p=valid['orig'];b=take(p,fixed);x,loc=pack(b,meta,dev)
        batch=dict(ids=x,lens=loc[:,0]+1,family=tensor(b['family_id'],dev),choices=tensor(b['choices'],dev),evidence=tensor(b['evidence_pos'],dev),row_id=tensor(fixed,dev))
        model.eval()
        ov=route_override(src,'geometry',step,fixed,seed)
        ov=tensor(ov,dev) if ov is not None else None
        with torch.no_grad(),autocast(dev):_,geo_route,_,_=model.decode(x,loc,batch['family'],ov)
        npz(path/'validation'/f'geometry_{step:04}.npz',row_id=fixed,route=geo_route.cpu().numpy())
        if arm=='G5gate' and step%50==0:
            with torch.no_grad(),autocast(dev):
                model.train();_,tr,tp,_=model.decode(x,loc,batch['family'])
                model.eval();_,er,ep,_=model.decode(x,loc,batch['family'])
                _,rr,rp,_=model.decode(x.flip([0]),loc.flip([0]),batch['family'].flip([0]))
            npz(path/'monitor'/f'gate_replay_{step:04}.npz',row_id=fixed,train_route=tr.cpu().numpy(),train_prob=tp.cpu().numpy(),eval_route=er.cpu().numpy(),
                eval_prob=ep.cpu().numpy(),reverse_route=rr.flip([0]).cpu().numpy(),reverse_prob=rp.flip([0]).cpu().numpy(),bias=model.load_bias.cpu().numpy())
        for name,records in spectra.record(model,batch,step,STEPS,ov).items():
            fields=None
            if name=='cache':
                extra=['previous_step','cosine_previous','angle_previous','overlap8_previous','overlap8_initial']
                fields=[k for k in records[0] if k not in extra]+extra
            append_csv(path/'monitor'/f'{name}.csv',records,fields)
    if start==0:check('val',valid,validx,0);monitor(0)
    for step in range(start+1,STEPS+1):
        model.train();ls,mix,weight=schedule(step);ix=sequence[step-1];b=edited(course[ls,'orig'],course[ls,'key_edit'],ix,step,seed)
        x,ps=pack(b,meta,dev,b['u_ids']);family=tensor(b['family_id'],dev);sup=tensors(b,ps,dev)
        extra=dict(binding_labels=tensor(b['binding_labels'],dev),query_lex=tensor(np.stack([b['person_token'],b['u_ids']],axis=1),dev),
                   query_type=torch.stack([2*family,2*family+1],1))
        optimizer.zero_grad(set_to_none=True);lr=.0015*min(1,step/40)*(.15+.85*(1+math.cos(math.pi*max(0,step-40)/(STEPS-40)))/2)
        for group in optimizer.param_groups:group['lr']=lr
        matched=route_override(src,'train',step,ix,seed,donor_train)
        ov=tensor(matched,dev) if matched is not None else None
        if weight>0:teacher.prepare(x,ps,sup,extra,mix)
        try:
            with autocast(dev):z,r,probs,structural=model.decode(x,ps,family,override=ov,annotations=sup if weight>0 else None)
        finally:teacher.remove()
        output=model.project(z);lu=F.cross_entropy(output[:,0],tensor(b['u_ids'],dev));ly=F.cross_entropy(output[:,1],tensor(b['answer_ids'],dev))
        lm=(lu+ly)/2;signals={**teacher.signals,**structural} if weight>0 else {}
        orth=model.overlap_loss(r) if arm in QO_ARMS else lm.new_zeros(())
        total=lm+weight*sum(WEIGHTS.get(k,0)*v for k,v in signals.items())+cfg['orth']*orth
        if arm=='G5gate':
            policy[step-1]=probs.detach().cpu().numpy();bias_log[step-1]=model.load_bias.cpu().numpy()
        route_history[step-1]=r.detach().cpu().numpy()
        total.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step();model.update_bias(r);batchprefix=int((ps[:,-1]+1).sum());prefix+=batchprefix;ids_rare=ix[b['frequency']==1];rare+=len(ids_rare);seen[ids_rare]=True
        num_bound=int((b['bindings'][:,:,0]>=0).sum()) if weight else 0
        # Unique additional annotated targets: each span triple (owner, relation class, value), two query/anchor positions, two evidence positions, and native binding index per memory slot.
        extra_labels=4*num_bound+6*BATCH if weight else 0;extra_total+=extra_labels
        lrow=dict(step=step,inputs=prefix,inputs_update=batchprefix,targets=2*BATCH*step,rare=rare,unique_rare=int(seen.sum()),stage=ls,teacher_mix=mix,aux_weight=weight,
                  extra_labels_update=extra_labels,cumulative_extra_labels=extra_total,memory_slots=num_bound,query_pairs=2*BATCH if weight else 0,
                  orth=float(orth),**{f'load{j}':int(c) for j,c in enumerate(np.bincount(route_history[step-1],minlength=4))},
                  lm=float(lm),u_loss=float(lu),y_loss=float(ly),total=float(total),grad_norm=float(grad),lr=lr,
                  **{k:float(signals[k]) if k in signals else 0 for k in [*WEIGHTS,'pointer_accuracy','value_accuracy']})
        append_csv(path/'updates.csv',[lrow])
        if writer:
            for name in ('lm','u_loss','y_loss','total','grad_norm','pointer_accuracy','value_accuracy'):writer.add_scalar('updates/'+name,lrow[name],step)
            writer.add_scalar('tokens/lm',float(lm),2*BATCH*step);writer.add_scalar('progress/tokens_seen',prefix,step)
        if step%25==0:monitor(step)
        if step%50==0:
            sc=check('val',valid,validx,step)
            print('native',step,'high u/y/dual',*[round(sc['high'][k],3) for k in ('u','orig','dual')],'rare dual',round(sc['rare']['dual'],3),flush=True)
        if step%100==0:
            local=check('short_local_orig',{'orig':short},np.arange(len(local_ix)),step)
            if src:
                with np.load(src/'validation'/f'oracle_source_diagnostic_{step:04}.npz') as donor:oo=loadmatched(donor['route'],local_ix,seed,'oracle_read_diagnostic')
            else:oo=None
            control=forced_pointer_score(model,valid['orig'],local_ix,meta,dev,oo)
            npz(path/'validation'/f'oracle_source_diagnostic_{step:04}.npz',row_id=control[:,0],u=control[:,1],y=control[:,2],u_correct=control[:,3],y_correct=control[:,4],route=control[:,5])
            print('positive',step,'native 2-sentence u/y',*[round(local['all'][k],3) for k in ('u','orig')],'oracle-source-only u/y',control[:,3:5].mean(0).round(3),flush=True)
        if step%250==0:
            torchsave(save,dict(step=step,weights=model.state_dict(),opt=optimizer.state_dict(),prefix=prefix,rare=rare,extra=extra_total,seen=seen,first=spectra.first,previous=spectra.previous,
                route_history=route_history[:step],policy=policy[:step] if policy is not None else None,bias_log=bias_log[:step] if bias_log is not None else None))
            if writer:writer.flush()
    npz(path/'train_routes.npz',route=route_history)
    if arm=='G5gate':
        assert np.array_equal((policy+bias_log[:,None]).argmax(-1),route_history)
        npz(path/'gate_policy.npz',prob=policy,pre_bias=bias_log,route=route_history,row_ids=sequence)
    torchsave(path/'model.pt',model.state_dict());conf=check('confirm',valid,confirm,STEPS)
    if writer:writer.close()
    final=[]
    for distance in (0,128,256):
        views={}
        for v in VIEWS:
            p=read_panel('test',variant=v,distance=distance);iid=np.arange(len(p['lengths']))
            ov=route_override(src,'test/'+f'{v}_{distance}',STEPS,iid,seed)
            out=predict(model,p,iid,meta,allids,dev,ov,gold_u=distance==0 and v in ('orig','key_edit'))
            npz(path/'predictions'/f'{v}_{distance}.npz',**out);views[v]=out
        for typ,a,b in [('key','orig','key_edit'),('exact_irrel','matched_ctrl_orig','matched_ctrl_edit')]:
            final.extend(summarize(views[a],views[b],STEPS,prefix,STEPS*BATCH,rare,int(seen.sum()),f'{typ}_{distance}'))
    dest=path/'test_summary.csv'
    if dest.exists():dest.unlink()
    append_csv(dest,final);test=next(x for x in final if x['scope']=='key_0' and x['family']==-1 and x['group']=='high')
    gate=min(conf['high']['orig'],conf['high']['dual'],test['orig'],test['dual'])>=.8
    write_json(path/'complete.json',dict(gate=gate,arm=arm+'bind',seed=seed,steps=STEPS,validation_high=conf['high'],test_high=test,
            inputs=prefix,supervised_tokens=2*STEPS*BATCH,additional_label_count=extra_total,checkpoint=digest(path/'model.pt')))
    print('complete',path,gate,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=17);p.add_argument('--arm',choices=GROUPS,default='G2');a=p.parse_args();run(a.seed,a.arm)
