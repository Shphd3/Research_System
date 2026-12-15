"""Per-seed science records for E04, paired uncertainty, independent u and documented phase criteria."""
import argparse
from itertools import product
from functools import lru_cache
import json
import os
from pathlib import Path
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import numpy as np
import pandas as pd

from micro_panel import OUT,E03DATA,GROUPS,SEEDS,DONOR
from data_panel import OPTIONS,load_text
from micro_run import ARMS
from thresholds import crossing,ratio_bounds,quantile_bounds,bootstrap_indices

BS,BF,_=bootstrap_indices()
ORIG_DIMS=['arm','seed','scope','group','family','n']
METRICS=['orig','key','dual','u','u4','y_true_u','unrestricted_y','unrestricted_dual','all16_y','loss_y']
COMP=[('G4','G3'),('G4','G2'),('G4','G1'),('G4','G6oracle'),('G5gate','G6gate'),('G5gate','G4'),('G2','G1'),('G1','G1plain')]


def bci(values):
    a=np.asarray(values,dtype=float)
    if a.shape!=(3,4) or not np.isfinite(a).all():return None
    draw=a[BS[:,:,None],BF[:,None,:]].mean((1,2))
    lo,hi=np.quantile(draw,[.025,.975]);return a.mean(),lo,hi


def compare(table,ids,comp,metrics):
    rows=[];table=table[table.family>=0]
    active=set(t for t,n in table.groupby('arm').seed.nunique().items() if n==3)
    comp=[(a,b) for a,b in comp if a in active and (b is None or b in active)]
    if not comp:return pd.DataFrame(rows)
    for key,t in table.groupby(ids):
        k=key if isinstance(key,tuple) else (key,)
        for a,b in comp:
            for metric in metrics:
                idx=['seed','family']
                tr=t[t.arm==a].set_index(idx)[metric]
                if b is not None:
                    ctl=t[t.arm==b].set_index(idx)[metric]
                    if set(tr.index)!=set(ctl.index):continue
                    tr=tr-ctl
                if len(tr)!=12:continue
                unit=tr.sort_index().to_numpy().reshape(3,4);coef=bci(unit)
                if coef is None:continue
                rows.append(dict(zip(ids,k),arm=a,baseline=b or '',metric=metric,mean=coef[0],lo=coef[1],hi=coef[2]))
    return pd.DataFrame(rows)


def native_losses(path):
    result=[]
    for file in sorted((path/'validation').glob('val_orig_*.npz')):
        step=int(file.stem.rsplit('_',1)[1])
        with np.load(file) as z:
            s=z['y_gold_u_scores'].astype(np.float64);gold=z['gold']
            norm=np.logaddexp.reduce(s,axis=1);true_u_y=-s[np.arange(len(gold)),gold]+norm
            for family in range(4):
                for group,freq in [('high',16),('rare',1)]:
                    mask=(z['family']==family)&(z['freq']==freq)
                    u=-z['u_gold_logprob'][mask].mean();y=-z['gold_logprob'][mask].mean()
                    result.append(dict(step=step,group=group,family=family,n=int(mask.sum()),u_nll=u,y_self_fed_u_nll=y,
                                  native_self_fed_mean_nll=(u+y)/2,y_true_u_four_choice_nll=true_u_y[mask].mean()))
    return result


def phase_scan(path,curves,gate):
    upd=pd.read_csv(path/'updates.csv').set_index('step')
    cache=pd.read_csv(path/'monitor/cache.csv');q=cache[(cache.layer==5)&(cache.op=='K')&(~cache.centered)].groupby('step').mean(numeric_only=True)
    cross=pd.read_csv(path/'monitor/across_layers.csv');xy=cross[cross.la>=6].groupby(['step','op']).overlap16.mean().unstack()
    ds=curves[(curves.scope=='val')&(curves.family==-1)].pivot(index='step',columns='group',values='dual')
    high=curves[(curves.scope=='val')&(curves.family==-1)&(curves.group=='high')].set_index('step')
    gate_steps=high.index[(high.orig>=.8)&(high.dual>=.8)]
    windows=[]
    for step in range(75,min(int(upd.index.max())-23,int(q.index.max())+1),25):
        if step not in q.index or step-25 not in q.index:continue
        a,b,c=upd.loc[step-50:step-26],upd.loc[step-25:step-1],upd.loc[step:step+24]
        if len(c)!=25:continue
        pre=a.lm.median()-b.lm.median();post=b.lm.median()-c.lm.median()
        gr=c.grad_norm.quantile(.9)/upd.loc[step-50:step-1].grad_norm.median()
        dk=q.loc[step,'top1']-q.loc[step-25,'top1'];ov=q.loc[step,'overlap8_previous']
        qo=xy.loc[step]-xy.loc[step-25]
        behavior=post>=.10 and post-pre>=.05 and gr>=1.5
        geom=dk<=-.05 and ov<.85
        positive=qo.Q<0 and qo.O<0
        lo=(step-1)//50*50;hi=((step+49)//50)*50
        if hi not in ds.index:continue
        gain=ds.loc[hi]-ds.loc[lo];progress=gain.high>0
        is_bind='teacher_mix' in upd.columns
        boundaries=[101,251,501,801,1000,1501,1850] if is_bind else [201,451,801,1201]
        changes=any(step-50<=i<=step+24 and i in upd.index and (is_bind or upd.loc[i,'fallback']) for i in boundaries)
        if is_bind:
            ramp=(upd.loc[step-50:step+24,'teacher_mix'].nunique()>1) or (upd.loc[step-50:step+24,'aux_weight'].nunique()>1)
        else:ramp=False
        stable_reading=bool(gate and len(gate_steps) and lo>=gate_steps.min())
        windows.append(dict(step=step,median_token_loss_before=b.lm.median(),median_token_loss_after=c.lm.median(),median_total_before=b.total.median(),median_total_after=c.total.median(),
             grad_median_history=upd.loc[step-50:step-1].grad_norm.median(),grad_p90_window=c.grad_norm.quantile(.9),decline=post,previous_decline=pre,acceleration=post-pre,grad_ratio=gr,
             k_top1= q.loc[step,'top1'],dk_top1=dk,k_angle=q.loc[step,'angle_previous'],overlap8=ov,
             erank_energy=q.loc[step,'erank_energy'],erank_sv=q.loc[step,'erank_sv'],q_overlap=xy.loc[step,'Q'],o_overlap=xy.loc[step,'O'],
             dq=qo.Q,do=qo.O,behavior=behavior,k_event=geom,qo_diverging=positive,historical=550<=step<=650,
             classic=bool(behavior and geom),all_geometry=bool(behavior and geom and positive),evaluation_before=lo,evaluation_after=hi,
             high_dual_gain=gain.high,rare_dual_gain=gain.rare,final_gate=gate,overlaps_course_change=changes,auxiliary_ramp=ramp,after_first_validation_gate=stable_reading,
             retrieval_link_measurable=bool(gate and behavior and geom and positive and progress),unforced_joint=bool(gate and behavior and geom and positive and progress and not changes and not ramp),
             post_gate_unforced_joint=bool(stable_reading and behavior and geom and positive and progress and not changes and not ramp)))
    return pd.DataFrame(windows)


def threshold_table(c):
    a=c[(c.scope=='val')&(c.group=='rare')&(c.family>=0)]
    rows=[];points=[];stats={}
    for arm,df in a.groupby('arm'):
        if sorted(df.seed.unique())!=list(SEEDS):continue
        steps=np.sort(df.step.unique())
        if len(steps)!=41:continue
        vals=df.pivot(index=['seed','family'],columns='step',values='dual').sort_index().to_numpy().reshape(3,4,41)
        for metric in ('rare','prefix_tokens','unique_rare'):
            dose=df[(df.family==0)].pivot(index='seed',columns='step',values=metric).sort_index().to_numpy()
            d=dose.mean(0);point=crossing(steps,d,vals.mean((0,1)))
            draws=[crossing(steps,cost,performance) for cost,performance in zip(dose[BS].mean(1),vals[BS[:,:,None],BF[:,None,:]].mean((1,2)))]
            stats[arm,metric]=(point,draws)
            points.append(dict(arm=arm,measure=metric,seed='pooled',**point.__dict__,censored_draw_fraction=np.mean([not x.observed for x in draws])))
            for i,s in enumerate(SEEDS):points.append(dict(arm=arm,measure=metric,seed=s,**crossing(steps,dose[i],vals[i].mean(0)).__dict__,censored_draw_fraction=None))
    for a,b in COMP:
        for metric in ('rare','prefix_tokens','unique_rare'):
            if (a,metric) not in stats or (b,metric) not in stats:continue
            proposal,ds1=stats[a,metric];control,ds2=stats[b,metric];low,high=ratio_bounds(control,proposal)
            pairs=np.asarray([ratio_bounds(y,x) for x,y in zip(ds1,ds2)]);bl,bh=quantile_bounds(*pairs.T)
            rows.append(dict(control=b,proposed=a,measure=metric,lower=low,upper=high,ci_lower=bl,ci_upper=bh,
                      control_censor_fraction=np.mean([not t.observed for t in ds2]),proposed_censor_fraction=np.mean([not t.observed for t in ds1])))
    return pd.DataFrame(points),pd.DataFrame(rows)


@lru_cache(maxsize=1)
def case_codec():
    from data_generate import Codec
    return Codec().tok


@lru_cache(maxsize=4096)
def decode_piece(token):
    return case_codec().decode([int(token)],skip_special_tokens=False).strip()


def raw_cases(test_docs,case_ids,arm,seed,path):
    case=[]
    for v in ['orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit']:
        with np.load(path/'predictions'/f'{v}_0.npz') as a:
            for i in case_ids:
                row=test_docs[i];f=row['family_id'];gold=a['gold'][i];raw=a['scores_four'][i].astype('float64')
                scores=np.exp(raw-raw.max());scores/=scores.sum();record=row['versions'].get(v,{})
                if v.startswith('matched_'):text=record.get('text','')
                else:text=record['text']
                if text:
                    lines=[s for s in text.splitlines() if (' respectively.' in s or 'respectively.' in s) and row['u'] in s]
                    person=[s for s in text.splitlines() if row['person'] in s and row['u'] in s]
                else:lines=[];person=[]
                u_id=int(a['u_pred'][i]);ent=row['u_choices'];cands=a['u_choice'][i];ut=next((ent[j] for j in range(4) if cands[j]==u_id),decode_piece(u_id))
                case.append(dict(arm=arm,seed=seed,id=row['id'],row_id=i,family=f,frequency=row['frequency'],question=row['question'],variant=v,
                     hop1=' | '.join(person),hop2=' | '.join(lines),gold_u=row['u'],generated_u=ut,u_correct=u_id==a['u_gold'][i],gold_y=OPTIONS[f][gold],
                     generated_u_id=u_id,predicted_y=OPTIONS[f][a['pred'][i]],p_gold4=scores[gold],p_gold_vocab=float(np.exp(a['gold_logprob'][i])),
                     route=int(a['route'][i]),answer_probs=json.dumps(dict(zip(OPTIONS[f],scores))),prompt=text))
    return case


def audit_routes(path,arm,seed,binding=False):
    if arm not in DONOR:return []
    source=path.parent/f"{DONOR[arm]}{'bind' if binding else ''}_{seed}";records=[]
    for scope,sub in [('train','train_routes.npz')]+[(p.stem,'predictions/'+p.name) for p in sorted((path/'predictions').glob('*.npz'))]+[(p.stem,'validation/'+p.name) for p in sorted((path/'validation').glob('*.npz'))]:
        with np.load(path/sub) as f,np.load(source/sub) as d:
            r=f['route'];don=d['route']
            if scope=='train':
                ok=np.array_equal(np.sort(r,axis=1),np.sort(don,axis=1))
            else:ok=np.array_equal(np.sort(r),np.sort(don))
            assert ok,(path,scope)
            records.append(dict(arm=arm,seed=seed,scope=scope,n=r.size,histogram_exact=ok,
                          agreement_fraction=float((r==don).mean())))
    return records


def run(allow_partial,binding=False):
    arms=GROUPS if binding else ARMS
    root=OUT.parent/'micro_pilot' if binding else OUT
    suffix='bind' if binding else ''
    output=root/'analysis';output.mkdir(exist_ok=True)
    done=[(a,s,root/f'{a}{suffix}_{s}') for a,s in product(arms,SEEDS) if (root/f'{a}{suffix}_{s}'/'complete.json').is_file()]
    if len(done)!=len(arms)*len(SEEDS) and not allow_partial:raise RuntimeError(f'{len(done)} of {3*len(arms)} runs complete')
    if not done:print('no complete arms');return
    docs=load_text('test');case_ids=[r[k] for r in json.loads((E03DATA/'case_pairs.json').read_text())['pairs'] for k in ('common_row','rare_row')]
    curves=[];tests=[];gates=[];phases=[];spectra=[];operators=[];leaves=[];cases=[];cert=[];conditions=[];subspaces=[];rstats=[];loss_curves=[]
    for arm,seed,path in done:
        curve=pd.read_csv(path/'curves.csv');curves.append(curve.assign(arm=arm,seed=seed))
        test=pd.read_csv(path/'test_summary.csv');tests.append(test.assign(arm=arm,seed=seed))
        va=curve[(curve.scope=='confirm')&(curve.group=='high')&(curve.family==-1)].iloc[0]
        te=test[(test.scope=='key_0')&(test.group=='high')&(test.family==-1)].iloc[0]
        gate=bool(min(va.orig,va.dual,te.orig,te.dual)>=.8)
        gates.append(dict(arm=arm,seed=seed,validation_n=va.n,val_high_orig=va.orig,val_high_dual=va.dual,
            test_n=te.n,test_high_orig=te.orig,test_high_dual=te.dual,validation_gate=min(va.orig,va.dual)>=.8,
            test_gate=min(te.orig,te.dual)>=.8,gate=gate,full_u=te.u,keyed_u=te.u4,y_gold_u=te.y_true_u))
        native=pd.DataFrame(native_losses(path));loss_curves.append(native.assign(arm=arm,seed=seed))
        phase=phase_scan(path,curve,gate)
        hl=native[native.group=='high'].groupby('step').native_self_fed_mean_nll.mean()
        phase['heldout_native_nll_before']=phase.evaluation_before.map(hl)
        phase['heldout_native_nll_after']=phase.evaluation_after.map(hl)
        phases.append(phase.assign(arm=arm,seed=seed))
        mon=path/'monitor'
        cache=pd.read_csv(mon/'cache.csv')
        spectra.append(cache[(cache.layer==5)&(cache.op=='K')].assign(arm=arm,seed=seed))
        w=pd.read_csv(mon/'weights.csv');operators.append(w[w.op.isin(['Q','O'])].assign(arm=arm,seed=seed))
        subspaces.append(pd.read_csv(mon/'across_layers.csv').assign(arm=arm,seed=seed))
        if (mon/'leaves.csv').exists():leaves.append(pd.read_csv(mon/'leaves.csv').assign(arm=arm,seed=seed))
        cases+=raw_cases(docs,case_ids,arm,seed,path);cert+=audit_routes(path,arm,seed,binding)
        for dist in (0,128,256):
            with np.load(path/'predictions'/f'orig_{dist}.npz') as z,np.load(path/'predictions'/f'key_edit_{dist}.npz') as k:
                u=z['u_pred']==z['u_gold'];good=z['pred']==z['gold'];dual=good&(k['pred']==k['gold']);r=z['route']
                for freq in (16,1):
                    for family in range(4):
                        ff=(z['freq']==freq)&(z['family']==family)
                        for condition,m in [('all',ff),('u right',ff&u),('u wrong',ff&~u)]:
                            if m.any():conditions.append(dict(arm=arm,seed=seed,distance=dist,freq=freq,family=family,condition=condition,n=int(m.sum()),
                                y_accuracy=float(good[m].mean()),paired_dual=float(dual[m].mean()),u_accuracy=float(u[m].mean())))
                        if np.all(r>=0):
                            counts=np.bincount(r[ff],minlength=4)
                            rstats.append(dict(arm=arm,seed=seed,distance=dist,freq=freq,family=family,**{f'leaf{j}':int(x) for j,x in enumerate(counts)}))
    pd.concat(loss_curves).to_csv(output/'native_validation_loss.csv',index=False)
    all_curves=pd.concat(curves);all_test=pd.concat(tests)
    all_curves.to_csv(output/'curves.csv',index=False);all_test.to_csv(output/'test_by_family_seed.csv',index=False)
    pd.DataFrame(gates).to_csv(output/'gate_by_arm_seed.csv',index=False);ph=pd.concat(phases);ph.to_csv(output/'phase_windows.csv',index=False)
    pd.concat(spectra).to_csv(output/'fixed_doc_K.csv',index=False);pd.concat(operators).to_csv(output/'QO_operators.csv',index=False)
    pd.concat(subspaces).to_csv(output/'QO_cross_layer.csv',index=False)
    if leaves:pd.concat(leaves).to_csv(output/'QO_cross_leaf.csv',index=False)
    from micro_geometry_ci import calculate
    calculate(output,pd.concat(spectra),pd.concat(operators),pd.concat(subspaces),pd.concat(leaves) if leaves else None)
    pd.DataFrame(conditions).to_csv(output/'two_hop_conditional.csv',index=False);pd.DataFrame(rstats).to_csv(output/'routing_by_family.csv',index=False)
    pd.DataFrame(cases).to_csv(output/'heldout_case_pairs.csv',index=False)
    if cert:pd.DataFrame(cert).to_csv(output/'control_snapshot_loads.csv',index=False)
    for key,table,fields in [('paired_endpoint',all_test,['scope','group']),('paired_learning_curve',all_curves[all_curves.scope=='val'],['step','group'])]:
        compared=compare(table,fields,[(a,None) for a in ARMS]+COMP,METRICS if key=='paired_endpoint' else ['orig','dual','u','y_true_u'])
        if len(compared):compared.to_csv(output/(key+'.csv'),index=False)
    points,ratios=threshold_table(all_curves);points.to_csv(output/'rare075_observations.csv',index=False);ratios.to_csv(output/'rare075_cost_ratios.csv',index=False)
    ph.groupby(['arm','seed','final_gate'],as_index=False)[['behavior','k_event','qo_diverging','classic','all_geometry','retrieval_link_measurable','unforced_joint']].sum().to_csv(output/'phase_by_seed.csv',index=False)
    print('complete runs',len(done),'of',len(arms)*3,'output',output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');p.add_argument('--binding',action='store_true');a=p.parse_args();run(a.partial,a.binding)
