"""Reconstruct native optimizer updates inside development-selected first-crossing intervals."""
import argparse
import csv

import numpy as np
import torch
from torch.nn import functional as F

from qwen_auto import formal_panel
from qwen_common import *
from qwen_fit import BATCH,REPLAY,LR,WIKI_CE,ORTH,batch_inputs,make_order,routing_inputs
from qwen_measure import bank,put_state,cache_at,cache_inputs,wiki_measure,project_choices


def reconstruct(seed,lower,upper,arms_checked,folder,model,stats):
    fit=OUT/f'fit_{seed}';st=torch.load(fit/f'step_{lower:03}/optimizer_and_rng.pt',map_location='cuda',weights_only=False)
    models=bank(seed);put_state(models,st);opts={a:torch.optim.AdamW(e.parameters(),lr=LR,weight_decay=0.) for a,e in models.items()}
    for a in ARMS:opts[a].load_state_dict(st['opts'][a])
    torch.set_rng_state(st['torch_rng'].cpu());torch.cuda.set_rng_state(st['cuda_rng'].cpu());np.random.set_state(st['numpy_rng'])
    bias=st['bias'];rate=st['rate'];wkl=st['wkl'];data=formal_panel(model,seed,'train');docs,_=langs('train')
    with np.load(fit/'data_order.npz') as z:order=z['entity'];worder=z['language'];wpos=z['language_prediction_position']
    _,course=qualified(seed)
    common=course['selected']['entity_input_tokens']+course['selected']['replay_input_tokens']
    max_prob_diff=0.;act=[]
    with np.load(fit/'training_routes.npz') as z:gold_routes={a:z[a] for a in ('gate','oracle','random_gate','random_oracle')};archived_prob=z['gate_prob']
    for step in range(lower+1,upper+1):
        sl=slice((step-1)*BATCH,step*BATCH);wsl=slice((step-1)*REPLAY,step*REPLAY);row=take(data,order[sl])
        x,pos,wtarg,nw=batch_inputs(row,docs,worder[wsl],wpos[wsl])
        raw_pos=torch.cat((tensor(row['raw_lengths'][:,None]-1),pos[BATCH:])) if 'raw_lengths' in row else None
        c=cache_at(model,x,pos,raw_pos);h0=baseline(model,c);gin=getattr(c,'routing_start',c.start)
        teacher=logits(model,native(model,x[BATCH:],pos[BATCH:])[:,0]);gold=tensor(row['answer_ids'])
        with torch.no_grad():_,p,g=gate_policy(models['gate'],gin,stats,bias)
        max_prob_diff=max(max_prob_diff,float(abs(cpu(p[:,0])-archived_prob[step-1]).max()))
        rr=routes_for(torch.cat([tensor(row['family_id'])[:,None],g[BATCH:]]),g,make_order(seed,step,BATCH,REPLAY))
        for a in gold_routes:
            if not np.array_equal(cpu(rr[a].flatten()),gold_routes[a][step-1]):raise RuntimeError('Reconstructed routing differs from the original training batch')
        for a,e in models.items():
            gain,prob,_=gate_policy(e,gin,stats,bias if a=='gate' else None)
            sel=prob.gather(-1,rr[a].unsqueeze(-1));ste=1+(sel-sel.detach()) if a=='gate' else None
            h=adapted(model,c,h0,e,rr[a],gain,ste);z=logits(model,h[:,0]);task=F.cross_entropy(z[:BATCH],gold)
            ce,kl=teacher_loss(z[BATCH:],teacher,wtarg);loss=task+WIKI_CE*ce+wkl*kl+ORTH*e.orth()
            opts[a].zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(e.parameters(),1.,error_if_nonfinite=True);opts[a].step()
        bias=next_bias(bias,torch.bincount(g.flatten(),minlength=4),rate)
        if step<upper:
            torchsave(folder/f'replayed_{step:03}.pt',dict(step=step,models={a:models[a].state_dict() for a in set(arms_checked)|{'gate'}},bias=bias.detach().clone()))
        used=order[:step*BATCH];rare=data['frequency'][used]==1
        entity=int(data['lengths'][used].sum())
        if 'selector_input_tokens' in data:entity+=int(data['selector_input_tokens'][used].sum()+data['bridge_input_tokens'][used].sum())
        replay=int(np.sum(1+wpos[:step*REPLAY]))
        act.append(dict(step=step,rare_exposures=int(rare.sum()),unique_rare=len(set(data['row_id'][used][rare].tolist())),
                        entity_input_tokens=entity,replay_input_tokens=replay,post_prefix_tokens=entity+replay,
                        all_prefix_tokens=common+entity+replay,entity_targets=step*BATCH,replay_targets=step*REPLAY))
        if 'world_id' in data:act[-1].update(unique_rare_worlds=len(np.unique(data['world_id'][used][rare])),unique_rare_queries=act[-1]['unique_rare'])
    official=torch.load(fit/f'step_{upper:03}/adapters.pt',map_location='cpu',weights_only=False)
    differences={a:max(float((v.detach().cpu()-official['models'][a][k]).abs().max()) for k,v in m.state_dict().items()) for a,m in models.items()}
    if max(differences.values())>1e-6 or max_prob_diff>2e-5:raise RuntimeError(f'Endpoint replay mismatch: {differences}, raw gate diff {max_prob_diff}')
    if any(act[-1][k]!=official['counts'][k] for k in ('rare_exposures','unique_rare','entity_input_tokens','replay_input_tokens','entity_targets','replay_targets')):raise ValueError('Reconstructed token ledger does not match the official endpoint')
    dump(folder/'verified.json',dict(seed=seed,lower=lower,upper=upper,maximum_parameter_abs_error=differences,
        maximum_training_gate_probability_abs_error=max_prob_diff,all_archived_hard_routes_match=True,exposures=act))


@torch.inference_mode()
def observations(seed,lo,hi,checked,folder,model,stats):
    bank_step={};bias_step={};classes=candidates(panel('train'))
    for step in range(lo+1,hi):
        z=torch.load(folder/f'replayed_{step:03}.pt',map_location='cuda',weights_only=False);allmodels=bank(seed)
        for name,state in z['models'].items():allmodels[name].load_state_dict(state)
        bank_step[step]={a:allmodels[a] for a in z['models']};bias_step[step]=z['bias']
    tasks={}
    for v in ('orig','key_edit'):
        p=formal_panel(model,seed,'test',v);ix=rare_indices(p)
        # Reproduce the primary 24-row test batches including non-rare donors. Only
        # the rare predictions are retained for this prespecified diagnostic.
        storage={a:{s:[] for s in range(lo+1,hi)} for a in checked};gate_rows={s:[] for s in range(lo+1,hi)}
        for off in range(0,len(p['labels']),24):
            ids=np.arange(off,min(off+24,len(p['labels'])));r=take(p,ids);rare=r['frequency']==1
            c,base=cache_inputs(model,r);gin=getattr(c,'routing_start',c.start);fam=tensor(r['family_id'])[:,None]
            perm=tensor(np.random.default_rng(206700+seed+off).permutation(len(ids)));pending={}
            def flush():
                for (ss,aa),rec in project_choices(model,pending,r,classes).items():storage[aa][ss].append(rec['pred4'][rare])
                pending.clear()
            for s,arms in bank_step.items():
                g=gate_policy(arms['gate'],gin,stats,bias_step[s])[2];routes=routes_for(fam,g,perm)
                gate_rows[s].append(cpu(g[:,0]).astype(np.uint8))
                if not rare.any():continue
                for a in checked:
                    e=arms[a];gain=gate_policy(e,gin,stats)[0];h=adapted(model,c,base,e,routes[a],gain)
                    pending[s,a]=h
                    if len(pending)==7:flush()
            if pending:flush()
        arrays={'row_id':p['row_id'][ix],'gold':p['answer_ids'][ix],'family':p['family_id'][ix],
                'all_row_id':p['row_id'],'gate_route_all':np.stack([np.concatenate(gate_rows[s]) for s in range(lo+1,hi)])}
        for a in checked:arrays[a]=np.stack([np.concatenate(storage[a][s]) for s in range(lo+1,hi)])
        compressed(folder/(v+'.npz'),**arrays);tasks[v]=arrays
    out=[];o,k=tasks['orig'],tasks['key_edit'];exposure={r['step']:r for r in jread(folder/'verified.json')['exposures']}
    for a in checked:
        for j,s in enumerate(range(lo+1,hi)):
            pair=(o[a][j]==o['gold'])&(k[a][j]==k['gold'])
            for f in range(4):
                mask=o['family']==f
                out.append(dict(seed=seed,arm=a,step=s,family=f,n=int(mask.sum()),both=int(pair[mask].sum()),**{v:w for v,w in exposure[s].items() if v!='step'}))
    with (folder/'rare_pair_by_update.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=out[0]);w.writeheader();w.writerows(out)


def ranges_from_validation():
    plan=jread(OUT/'selection.json');ranges={}
    for arm in ARMS:
        ss=[plan['seeds'][str(s)]['arms'][arm] for s in SEEDS]
        tags={r['first_unconstrained_step'] for r in ss}
        curve=np.mean([[v['rare_pair'] for v in r['all_points']] for r in ss],axis=0);ix=np.flatnonzero(curve>=.75)
        if len(ix):
            pooled=STEPS[ix[0]];tags.add(pooled)
            # A crossing early enough to inspect exhaustively gets every update
            # from zero, including previous grid intervals that could hide a transient hit.
            if pooled<=160:tags.update(s for s in STEPS if 0<s<=pooled)
        for upper in tags-{None,0}:
            lower=STEPS[STEPS.index(upper)-1];ranges.setdefault((lower,upper),set()).add(arm)
    return {k:sorted(v) for k,v in sorted(ranges.items())}


def main(seed):
    ranges=ranges_from_validation()
    model=LookupModel.from_checkpoint(qualified(seed)[0]);stats=torch.load(OUT/f'fit_{seed}'/'normalizer.pt',map_location='cuda',weights_only=False)
    root=OUT/f'refine_{seed}';root.mkdir(exist_ok=True)
    for (lo,hi),arms in ranges.items():
        folder=root/f'{lo:03}_{hi:03}';folder.mkdir(exist_ok=True)
        if not (folder/'verified.json').exists():reconstruct(seed,lo,hi,arms,folder,model,stats)
        if not (folder/'rare_pair_by_update.csv').exists():observations(seed,lo,hi,arms,folder,model,stats)
    dump(root/'scan_complete.json',dict(seed=seed,intervals=[dict(lower=lo,upper=hi,arms=a) for (lo,hi),a in ranges.items()],
        selection_sha=digest(OUT/'selection.json'),scope='Optional descriptive secondary positions; no model or budget adjustments; the primary ten checkpoints and censoring stay fixed.'))


def load_curves():
    from qwen_aggregate import counts
    ranges=ranges_from_validation();rows=[]
    for s in SEEDS:
        base=OUT/f'refine_{s}'
        if not (base/'scan_complete.json').is_file():raise RuntimeError('Waiting for all three replayed curves')
        for (lo,hi),active in ranges.items():
            with (base/f'{lo:03}_{hi:03}'/'rare_pair_by_update.csv').open() as f:
                rows.extend([{k:(v if k=='arm' else int(v)) for k,v in z.items()} for z in csv.DictReader(f)])
        for step in STEPS:
            loc=OUT/f'confirm_{s}'/f'step_{step:03}'
            with np.load(loc/'test_d0_orig.npz') as o,np.load(loc/'test_d0_key_edit.npz') as k:
                cost=counts(loc,step,s)
                for a in ARMS:
                    y=(o[a+'__pred4']==o['answer_ids'])&(k[a+'__pred4']==k['answer_ids'])
                    for family in range(4):
                        mask=(o['frequency']==1)&(o['family_id']==family)
                        rows.append(dict(seed=s,arm=a,step=step,family=family,n=int(mask.sum()),both=int(y[mask].sum()),
                            rare_exposures=cost['rare_exposures'],unique_rare=cost['unique_rare'],entity_input_tokens=cost['entity_input_tokens'],
                            replay_input_tokens=cost['replay_input_tokens'],post_prefix_tokens=cost['total_input_tokens'],
                            all_prefix_tokens=cost['total_input_tokens']+cost['course_input_tokens'],entity_targets=cost['entity_targets'],replay_targets=cost['replay_targets']))
    lookup={(r['seed'],r['arm'],r['step'],r['family']):r for r in rows}
    if len(lookup)!=len(rows):raise ValueError('Duplicate off-grid or official cells')
    return lookup


def certificate_plan():
    plan_path=OUT/'refine_candidates.json'
    if plan_path.is_file():return jread(plan_path)
    lookup=load_curves();channels={}
    for arm in ARMS:
        observed=sorted({k[2] for k in lookup if k[1]==arm})
        c=[[np.mean([lookup[s,arm,step,f]['both']/lookup[s,arm,step,f]['n'] for f in range(4)]) for step in observed] for s in SEEDS]
        avg=np.mean(c,axis=0)
        def pick(v):
            hit=np.flatnonzero(np.asarray(v)>=.75);i=int(hit[0]) if len(hit) else None
            return None if i is None else dict(step=observed[i],previous_observed=observed[i-1] if i>0 else None,
                all_integer_steps_through_first_hit=observed[:i+1]==list(range(observed[i]+1)),fraction=float(v[i]))
        channels[arm]=dict(pooled=pick(avg),singles={str(s):pick(x) for s,x in zip(SEEDS,c)},observed_steps=observed)
    plan=dict(arms=channels,selection_sha=digest(OUT/'selection.json'),threshold=.75,
        eligibility='One pooled and one per-seed earliest behavioral hit on actually covered steps are prespecified for full held-out Wiki/entropy. Uncovered earlier updates and later qualifying attempts remain distinguishable.')
    immutable_json(plan_path,plan);return plan


@torch.inference_mode()
def certify(seed):
    plan=certificate_plan();root=OUT/f'refine_{seed}';result=root/'certificates.json'
    if result.is_file():return
    asked={}
    for a,item in plan['arms'].items():
        for hit in (item['pooled'],item['singles'][str(seed)]):
            if hit is not None:asked.setdefault(hit['step'],set()).add(a)
    model=LookupModel.from_checkpoint(qualified(seed)[0]);fold=OUT/f'fit_{seed}'
    stats=torch.load(fold/'normalizer.pt',map_location='cuda',weights_only=False);val=formal_panel(model,seed,'validation')
    gate_val=routing_inputs(model,val,np.arange(len(val['labels'])));rows=[]
    for step,needed in sorted(asked.items()):
        if step in STEPS:
            base=OUT/f'confirm_{seed}'/f'step_{step:03}';wpath=base/'wiki_test.npz'
            with np.load(base/'test_d0_orig.npz') as zz:test_entropy=ent(zz['gate__route'])
            with np.load(fold/f'step_{step:03}'/'validation_d0_orig.npz') as zz:valid_entropy=ent(zz['gate__route'])
        else:
            interval=next((v for v in ranges_from_validation() if v[0]<step<v[1]),None)
            if interval is None:raise ValueError('No off-grid checkpoint')
            lo,hi=interval;dest=root/f'{lo:03}_{hi:03}'
            st=torch.load(dest/f'replayed_{step:03}.pt',map_location='cuda',weights_only=False);allarms=bank(seed);names=needed|{'gate'}
            arms={a:allarms[a] for a in names}
            for a,e in arms.items():e.load_state_dict(st['models'][a])
            valid_entropy=ent(cpu(gate_policy(arms['gate'],gate_val,stats,st['bias'])[2]))
            with np.load(dest/'orig.npz') as z:test_entropy=ent(z['gate_route_all'][step-lo-1])
            wpath=dest/f'wiki_candidate_{step:03}.npz'
            if not wpath.is_file():compressed(wpath,**wiki_measure(model,arms,stats,st['bias'],seed,'test',True))
        with np.load(wpath) as w:
            if w['frozen_native'].shape!=(72,192):raise ValueError('Incomplete off-grid Wiki certificate')
            for a in needed:
                dv=float((w[a].astype(float)-w['frozen_native']).mean())
                rows.append(dict(seed=seed,step=step,arm=a,wiki_delta=dv,wiki_n=13824,validation_gate_h=valid_entropy,
                    test_gate_h=test_entropy,at_budget=(dv<=.05 and (a!='gate' or min(valid_entropy,test_entropy)>1.5)),source=str(wpath),source_sha=digest(wpath)))
    dump(result,dict(seed=seed,candidates_sha=digest(OUT/'refine_candidates.json'),rows=rows))


def aggregate():
    from qwen_aggregate import write
    from qwen_report import seed_family_interval
    plan=certificate_plan();lookup=load_curves();cells=sorted(lookup.values(),key=lambda r:(r['arm'],r['step'],r['seed'],r['family']))
    write(OUT/'refined_per_update_family_counts.csv',cells)
    summaries=[];certs=[]
    for seed in SEEDS:certs+=jread(OUT/f'refine_{seed}'/'certificates.json')['rows']
    cert={(r['seed'],r['arm'],r['step']):r for r in certs}
    for a,ch in plan['arms'].items():
        for step in ch['observed_steps']:
            grid=np.array([[lookup[s,a,step,f]['both']/lookup[s,a,step,f]['n'] for f in range(4)] for s in SEEDS])
            ci=seed_family_interval(grid);cover=all((s,a,step) in cert for s in SEEDS)
            doses={k:np.mean([lookup[s,a,step,0][k] for s in SEEDS]) for k in ('rare_exposures','unique_rare','post_prefix_tokens','all_prefix_tokens','entity_targets','replay_targets')}
            summaries.append(dict(arm=a,step=step,original_grid=step in STEPS,accuracy=float(grid.mean()),low95=float(ci[0]),high95=float(ci[1]),**doses,
                coverage_all_updates_from_zero=(list(range(step+1))==[v for v in ch['observed_steps'] if v<=step]),
                wiki_entropy_certified_all_seeds=cover,all_three_within_budget=(all(cert[s,a,step]['at_budget'] for s in SEEDS) if cover else '')))
    write(OUT/'refined_update_curves.csv',summaries)
    if certs:write(OUT/'refined_wiki_certificates.csv',certs)
    dump(OUT/'refined_summary.json',dict(plan_sha=digest(OUT/'refine_candidates.json'),covered_cells=len(cells),covered_means=len(summaries),
        qualifying_candidates=certs,scope='Ten-point primary estimator stays unchanged. Full integer-step first crossing requires complete coverage from zero; otherwise the crossing is local to observed intervals.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,default=17)
    p.add_argument('--stage',choices=('scan','plan','certify','aggregate'),default='scan');a=p.parse_args()
    if a.stage in ('scan','certify'):init(a.seed);(main if a.stage=='scan' else certify)(a.seed)
    elif a.stage=='plan':certificate_plan()
    else:aggregate()
