"""Source- and seed-paired E03 adjudication. It consumes completed train records only."""
from pathlib import Path
import argparse
import itertools
import json
import os

os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import pandas as pd

from data_panel import ROOT as DATA, load_panel
from micro_model import ARMS,CONTROL_SOURCE

OUT=DATA.parent/'results/micro'
SEEDS=(17,29,43)
rng=np.random.default_rng(12031743)
BS=rng.integers(3,size=(1000,3));BF=rng.integers(4,size=(1000,4))
GROUPS={'all':None,'high':16,'eight':8,'three':3,'rare':1}

def bootstrap(x):
    return x[BS[:,:,None],BF[:,None,:]].mean((1,2))

def ci(x):
    b=bootstrap(x);lo,hi=np.quantile(b,[.025,.975]);return dict(mean=x.mean(),lo=lo,hi=hi)

def groupmeans(values,meta,group):
    m=np.ones(len(values),bool) if GROUPS[group] is None else meta['freq']==GROUPS[group]
    return np.array([np.mean(values[m&(meta['family']==f)]) for f in range(4)])

def read(p):
    with np.load(p) as z:return dict(z)

def adjudicate(src):
    (src/'analysis').mkdir(exist_ok=True)
    final={};thresholds={};pairs=[];acc=[];conf=[];dose=[];cert=[];phases=[];all_spec=[];all_read=[];cross_layers=[]
    curve_records=[];projection_checks=[];route_transfer={};route_counts=[];inventory=[]
    orders={};signatures=set()
    arms=[a for a in ARMS if all((src/f'{a}_{s}'/'complete.json').exists() for s in SEEDS)]
    if not arms:raise RuntimeError('No complete three-seed arm yet')
    config=json.loads((src/f'{arms[0]}_{SEEDS[0]}'/'config.json').read_text());steps=config['steps']
    train=load_panel('train');trainprobe=np.sort(np.concatenate([np.flatnonzero(train['combo_id']==i)[:32] for i in range(16)]))
    for arm in arms:
        per={};dynamic={};dynamic_high={};token=[]
        for seed in SEEDS:
            path=src/f'{arm}_{seed}';cs=pd.read_csv(path/'curves.csv')
            cfg=json.loads((path/'config.json').read_text());done=json.loads((path/'complete.json').read_text())
            assert done['seed']==cfg['seed']==seed and cfg['arm']==done['arm']==arm
            assert cfg['steps']==done['steps']==steps and cfg['batch']==done['batch']==config['batch']
            assert cfg['capacity']['active']==config['capacity']['active'] and cfg['panel_sha256']==config['panel_sha256']
            assert cfg['row_order_sha256']==orders.setdefault(seed,cfg['row_order_sha256'])
            signatures.add(tuple(sorted(cfg['code_sha256'].items())))
            inventory.append(dict(arm=arm,seed=seed,hardware=cfg['hardware'],pytorch=cfg['pytorch'],
                                  active=cfg['capacity']['active'],total=cfg['capacity']['total'],leaf_active=cfg['capacity']['selected_leaf'],
                                  prefix_tokens=done['prefix_tokens'],prediction_tokens=done['prediction_tokens'],
                                  order_sha256=cfg['row_order_sha256'],checkpoint_sha256=done['checkpoint_sha256'],
                                  train_sha256=cfg['panel_sha256']['train'],val_sha256=cfg['panel_sha256']['val'],
                                  views=len(list((path/'predictions').glob('*.npz')))))
            sec=cs[(cs.scope=='val')&(cs.group=='rare')].sort_values('step')
            stage=sec.step.to_numpy();token.append(sec.prefix_tokens.to_numpy())
            zstep={};highstep={}
            for u in stage:
                raw=read(path/f'val_{u:04}.npz')
                rar=raw['freq']==1
                zstep[u]=np.array([np.mean(raw['pred'][rar&(raw['family']==f)]==raw['gold'][rar&(raw['family']==f)]) for f in range(4)])
                high=raw['freq']==16
                highstep[u]=np.array([np.mean(raw['pred'][high&(raw['family']==f)]==raw['gold'][high&(raw['family']==f)]) for f in range(4)])
            dynamic[seed]=np.stack(list(zstep.values()),axis=-1)
            dynamic_high[seed]=np.stack(list(highstep.values()),axis=-1)
            z=read(path/'route_schedule.npz')
            if arm not in ['G1','G2']:
                x=train['frequency'][trainprobe]==16
                route=z[f'trainprobe_{steps}'][x];truth=train['family_id'][trainprobe][x]
                best=max(itertools.permutations(range(4)),key=lambda p: (np.array(p)[route]==truth).sum())
            for dist in (0,128,256):
                rows={k:read(path/'predictions'/f'{k}_{dist}.npz') for k in ['orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit']}
                o,k,n,co,c=[rows[x] for x in ['orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit']]
                for v in rows.values():assert np.array_equal(o['row_id'],v['row_id']) and np.array_equal(o['family'],v['family'])
                for label,v in rows.items():
                    projection_checks.append(dict(arm=arm,seed=seed,variant=label,distance=dist,n=len(v['gold']),
                        max_abs_logit_error=float(v['direct_maxerr'].max()),mean_abs_max_error=float(v['direct_maxerr'].mean()),
                        candidate_argmax_disagreements=int(np.count_nonzero(v['pred']!=v['direct_pred']))))
                good=o['pred']==o['gold']
                metric={'accuracy':good,'acc16':o['pred16']==o['family']*4+o['gold'],
                        'blind16_correct_rule_vocabulary':o['pred16']//4==o['family'],
                        'full_vocab_top1':o['vocab_pred']==o['answer_ids'],
                        'key_both':good&(k['pred']==k['gold']),'irrel_both_same_orig':good&(n['pred']==n['gold']),
                        'irrel_both_exact':(co['pred']==co['gold'])&(c['pred']==c['gold']),
                        'orig_minus_key_answer_margin_nat':(o['scores_four'][np.arange(len(good)),o['gold']]-o['scores_four'][np.arange(len(good)),k['gold']])-(k['scores_four'][np.arange(len(good)),o['gold']]-k['scores_four'][np.arange(len(good)),k['gold']]),
                        'full_vocab_nll':-o['gold_logprob']}
                if arm not in ('G1','G2'):
                    metric['route_high_fit_test_agreement']=np.array(best)[o['route']]==o['family']
                    metric['route_key_stability']=o['route']==k['route']
                    if dist==0:
                        distribution=[]
                        for frequency in (16,1):
                            subset=o['freq']==frequency
                            hist=np.bincount(o['route'][subset],minlength=4).astype(float)
                            hist/=hist.sum()
                            nz=hist[hist>0]
                            route_counts.append(dict(arm=arm,seed=seed,frequency=frequency,
                                load0=hist[0],load1=hist[1],load2=hist[2],load3=hist[3],
                                effective_leaves=np.exp(-(nz*np.log(nz)).sum()),
                                normalized_entropy=-(nz*np.log(nz)).sum()/np.log(4)))
                            group=np.stack([np.bincount(o['route'][subset&(o['family']==f)],minlength=4) for f in range(4)])
                            distribution.append(group/group.sum(1,keepdims=True))
                        matrix=distribution[0]@distribution[1].T
                        within=matrix.diagonal();different=(matrix.sum(1)-within)/3
                        for label,amount in [('same_family',within),('different_family',different),('selectivity',within-different)]:
                            route_transfer.setdefault((arm,label),[]).append(amount)
                for g in GROUPS:
                    for what,vals in metric.items():per.setdefault((dist,g,what),[]).append(groupmeans(vals,o,g))
                    if arm not in ('G1','G2') and dist==0:
                        m=np.ones(len(good),bool) if GROUPS[g] is None else o['freq']==GROUPS[g]
                        for f,l in itertools.product(range(4),range(4)):
                            conf.append(dict(arm=arm,seed=seed,group=g,family=f,leaf=l,assigned_family=best[l],
                                             n=int((m&(o['family']==f)&(o['route']==l)).sum())))
                if arm in CONTROL_SOURCE:
                    donor=src/f'{CONTROL_SOURCE[arm]}_{seed}'
                    for variant,v in rows.items():
                        routed=read(donor/'predictions'/f'{variant}_{dist}.npz')['route']
                        exact=np.array_equal(np.bincount(routed,minlength=4),np.bincount(v['route'],minlength=4))
                        assert exact
                        cert.append(dict(arm=arm,seed=seed,scope=f'{variant}_{dist}',n=len(good),equal_load=exact))
            if arm in CONTROL_SOURCE:
                donor=np.load(src/f'{CONTROL_SOURCE[arm]}_{seed}'/'route_schedule.npz')
                exact=np.array_equal(np.sort(z['train'],axis=1),np.sort(donor['train'],axis=1));assert exact
                cert.append(dict(arm=arm,seed=seed,scope='every_training_batch',n=len(z['train']),equal_load=exact))
            monitor=path/'monitor';u=pd.read_csv(path/'updates.csv');cache=pd.read_csv(monitor/'cache.csv')
            q=cache[(cache.layer==5)&(cache.op=='K')&(~cache.centered)].groupby('step').mean(numeric_only=True)
            for t in range(75,steps-24,25):
                def median(a,b):return float(u[(u.step>=a)&(u.step<=b)].lm.median())
                pre=median(t-50,t-26)-median(t-25,t-1)
                post=median(t-25,t-1)-median(t,t+24)
                ratio=u[(u.step>=t)&(u.step<t+25)].grad_norm.quantile(.9)/u[(u.step>=t-50)&(u.step<t)].grad_norm.median()
                end=q.index[q.index>=t][0];pi=q.index.get_loc(end)-1;begin=q.index[pi]
                dk=q.loc[end,'top1']-q.loc[begin,'top1'];ov=q.loc[end,'overlap8_previous']
                behavior=(post>=.10) and (post-pre>=.05) and ratio>=1.5
                geom=(dk<=-.05) and ov<.85
                left=max(int(s) for s in stage if s<t);right=min(int(s) for s in stage if s>=t)
                rare_gain=zstep[right].mean()-zstep[left].mean()
                high_gain=highstep[right].mean()-highstep[left].mean()
                phases.append(dict(arm=arm,seed=seed,step=t,previous_loss_drop=pre,next_loss_drop=post,loss_drop_acceleration=post-pre,
                                   grad_p90_vs_prevmedian=ratio,spectrum_start=begin,spectrum_end=end,
                                   k_top1_change=dk,k_top8_overlap=ov,behavior_candidate=behavior,
                                   geometry_candidate=geom,joint_candidate=bool(behavior and geom),historical_window=550<=t<=650,
                                   accuracy_start=left,accuracy_end=right,rare_gain=rare_gain,high_gain=high_gain,
                                   rare_minus_high_gain=rare_gain-high_gain))
            for tag,df,keys,cols in [
                ('cache',cache,['step','layer','op','centered'],['top1','erank_energy','erank_sv','overlap8_previous','angle_previous','overlap8_initial']),
                ('weight',pd.read_csv(monitor/'weights.csv'),['step','layer','op','side'],['top1','erank_energy','erank_sv']),
                ('leaf',pd.read_csv(monitor/'leaves.csv') if (monitor/'leaves.csv').exists() else None,['step','layer','op'],['overlap16'])]:
                if df is None:continue
                v=df.groupby(keys)[cols].mean().reset_index().assign(arm=arm,seed=seed,measurement=tag);all_spec.append(v)
            cross_layers.append(pd.read_csv(monitor/'across_layers.csv').assign(arm=arm,seed=seed))
            all_read.append(pd.read_csv(monitor/'evidence.csv').assign(arm=arm,seed=seed))
        vals={k:np.stack(v) for k,v in per.items()};final[arm]=vals
        for (d,g,m),x in vals.items():acc.append(dict(arm=arm,distance=d,group=g,metric=m,**ci(x)))
        trajectories=np.stack([dynamic[s] for s in SEEDS]);T=np.array(token)
        raw=trajectories.mean((0,1));boots=trajectories[BS[:,:,None],BF[:,None,:]].mean((1,2))
        coord=T.mean(0);boot_coord=T[BS].mean(1)
        for grp,arr in [('rare',trajectories),('high',np.stack([dynamic_high[s] for s in SEEDS]))]:
            sim=arr[BS[:,:,None],BF[:,None,:]].mean((1,2))
            point=arr.mean((0,1));lo,hi=np.quantile(sim,[.025,.975],axis=0)
            for j,step in enumerate(stage):
                curve_records.append(dict(arm=arm,group=grp,step=int(step),mean=point[j],lo=lo[j],hi=hi[j],
                                          prefix_tokens_mean=coord[j],prediction_tokens=int(step)*config['batch']))
        hit=np.flatnonzero(raw>=.70);first=int(hit[0]) if len(hit) else None
        bhit=(boots>=.70);bany=bhit.any(1);bidx=np.argmax(bhit,axis=1)
        bthreshold=np.where(bany,boot_coord[np.arange(1000),bidx],np.inf)
        thresholds[arm]=(coord[first] if first is not None else np.inf,bthreshold)
        for i,s in enumerate(SEEDS):
            h=np.flatnonzero(trajectories[i].mean(0)>=.70)
            series=trajectories[i].mean(0)>=.70
            hold=np.flatnonzero(series[:-1]&series[1:])
            hold_start=int(hold[0]) if len(hold) else None
            dose.append(dict(arm=arm,seed=s,first_step=(int(stage[h[0]]) if len(h) else None),
                             first_tokens=(int(T[i,h[0]]) if len(h) else None),
                             previous_below_step=(int(stage[h[0]-1]) if len(h) and h[0]>0 else None),
                             two_consecutive_first_step=(int(stage[hold_start]) if hold_start is not None else None),
                             two_consecutive_confirmed_step=(int(stage[hold_start+1]) if hold_start is not None else None),
                             two_consecutive_first_tokens=(int(T[i,hold_start]) if hold_start is not None else None),
                             last_step=int(stage[-1]),last_tokens=T[i,-1],
                             final_rare=trajectories[i,:,-1].mean(),threshold=.70))
    for arm,vals in final.items():
        for baseline in ('G1','G2','G3','G4','G4free','G6gate','G6cluster','G6oracle'):
            if baseline not in final or baseline==arm:continue
            for (dist,g,m),x in vals.items():
                if (dist,g,m) not in final[baseline]:continue
                pairs.append(dict(arm=arm,baseline=baseline,distance=dist,group=g,metric=m,**ci(x-final[baseline][dist,g,m])))
    rat=[]
    for arm,(t,bt) in thresholds.items():
        for baseline,(s,bs) in thresholds.items():
            if baseline not in ('G1','G2','G3') or arm==baseline:continue
            valid=np.isfinite(bt)&np.isfinite(bs)
            both=bool(np.isfinite(t) and np.isfinite(s))
            # Interval withheld if any bootstrap replicate is right-censored.
            row=dict(arm=arm,baseline=baseline,threshold=.70,first_tokens=t if np.isfinite(t) else None,
                     baseline_first_tokens=s if np.isfinite(s) else None,efficiency_ratio=s/t if both else None,
                     joint_reached_draws=int(valid.sum()),bootstrap_draws=1000,
                     lo=float(np.quantile(bs/bt,.025)) if np.all(valid) else None,
                     hi=float(np.quantile(bs/bt,.975)) if np.all(valid) else None,
                     arm_reached_draws=int(np.isfinite(bt).sum()),baseline_reached_draws=int(np.isfinite(bs).sum()))
            rat.append(row)
    an=src/'analysis'
    assert len(signatures)==1 and all(row['views']==15 for row in inventory)
    transfer=[dict(arm=arm,metric=key,baseline=None,**ci(np.stack(value))) for (arm,key),value in route_transfer.items()]
    for (arm,key),value in route_transfer.items():
        base=CONTROL_SOURCE.get(arm)
        if base is not None and (base,key) in route_transfer:
            transfer.append(dict(arm=base,metric=key,baseline=arm,
                                 **ci(np.stack(route_transfer[base,key])-np.stack(value))))
    for fn,rows in [('metrics',acc),('paired_arms',pairs),('threshold_by_seed',dose),('efficiency_vs_baseline',rat),
                    ('route_confusion_train_aligned',conf),('control_load_audit',cert),('phase_all_windows',phases),
                    ('validation_curves_paired',curve_records),('fp32_projection_checks',projection_checks),
                    ('cross_shell_route_transfer',transfer),('rare_high_load_by_seed',route_counts),
                    ('audit_run_inventory',inventory)]:
        pd.DataFrame(rows).to_csv(an/(fn+'.csv'),index=False)
    pd.concat(all_spec,ignore_index=True).to_csv(an/'spectra_by_seed.csv',index=False)
    pd.concat(cross_layers,ignore_index=True).to_csv(an/'pairwise_layers_by_seed.csv',index=False)
    pd.concat(all_read,ignore_index=True).to_csv(an/'evidence_reads_by_doc.csv',index=False)
    print('complete data:',','.join(arms),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=OUT);adjudicate(p.parse_args().root)
