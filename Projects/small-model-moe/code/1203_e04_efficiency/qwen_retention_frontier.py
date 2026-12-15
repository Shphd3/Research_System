"""Report observed task/retention tradeoffs at fixed post-training update strengths."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import numpy as np

def score(seed):
    import torch
    from qwen_common import OUT,ARMS,init,tensor,take,cpu,LookupModel,qualified,jread,panel,candidates,torchsave,compressed,dump,digest,gate_policy,routes_for,adapted
    from qwen_measure import bank,put_state,cache_inputs,project_choices
    from qwen_auto import formal_panel
    from qwen_budget import scaled_wiki,tag
    init(seed)
    final=OUT/f'confirm_{seed}/step_600'
    fit=OUT/f'fit_{seed}';dest=OUT/'retention_frontier'/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    if not (OUT/f'confirm_{seed}/result.json').is_file():raise ValueError('Full prespecified evaluation must precede this diagnostic')
    m=LookupModel.from_checkpoint(qualified(seed)[0]);arms=bank(seed);st=torch.load(fit/'step_600/adapters.pt',map_location='cuda',weights_only=False);put_state(arms,st)
    stats=torch.load(fit/'normalizer.pt',map_location='cuda',weights_only=False)
    levels=(.25,.5,.75);classes=candidates(panel('train'));spec={a:levels for a in ARMS}
    with torch.inference_mode():
        wfile=dest/'wiki.npz'
        if not wfile.is_file():compressed(wfile,**scaled_wiki(m,arms,stats,st['bias'],seed,'test',final/'wiki_test.npz',spec))
        for view in ('orig','key_edit','matched_ctrl_orig','matched_ctrl_edit'):
            file=dest/(view+'.npz')
            if file.is_file():continue
            p=formal_panel(m,seed,'test',view);obs=defaultdict(list)
            for off in range(0,len(p['row_id']),24):
                idx=np.arange(off,min(off+24,len(p['row_id'])));row=take(p,idx);cache,b=cache_inputs(m,row)
                gin=getattr(cache,'routing_start',cache.start)
                pol={a:gate_policy(e,gin,stats,st['bias'] if a=='gate' else None) for a,e in arms.items()}
                perm=tensor(np.random.default_rng(206700+seed+off).permutation(len(idx)))
                route=routes_for(tensor(row['family_id'])[:,None],pol['gate'][2],perm)
                for alpha in levels:
                    features={a:adapted(m,cache,b,e,route[a],pol[a][0]*alpha) for a,e in arms.items()}
                    rec=project_choices(m,features,row,classes)
                    for a,z in rec.items():obs[a+'__'+tag(alpha)].append(z['pred4'])
            compressed(file,**{k:np.concatenate(v) for k,v in obs.items()},**{k:p[k] for k in ('row_id','frequency','family_id','answer_ids')})
        dump(dest/'complete.json',dict(seed=seed,step=600,amplitudes=[0,.25,.5,.75,1],checkpoint=digest(fit/'step_600/adapters.pt'),
             wiki=13824,rare_pairs=1024,scope='All fixed settings reported. No held-out operating point used to select an architecture.'))

def aggregate():
    import pandas as pd
    from paired_efficiency import Q,ARMS,SEEDS,OUT
    from qwen_endpoint_e04 import summarize
    result=[];points=[]
    for s in SEEDS:
        full=Q/f'confirm_{s}/step_600';folder=Q/'retention_frontier'/f'seed_{s}'
        assert (folder/'complete.json').is_file()
        with np.load(full/'wiki_test.npz') as a,np.load(folder/'wiki.npz') as b:
            ref=a['frozen_native'].astype(float);domains=a['domain']
            for arm in ARMS:
                for alpha in (0.,.25,.5,.75,1.):
                    key='course' if alpha==0 else arm if alpha==1 else arm+'__a'+f'{int(alpha*100):03}'
                    raw=alpha in (0.,1.);arr=a if raw else b
                    costs=arr[key].astype(float)-ref
                    for dom in range(9):result.append(dict(seed=s,arm=arm,alpha=alpha,metric='wiki',group=dom,value=costs[domains==dom].mean()))
                    for metric,pair in [('key',('orig','key_edit')),('strict_irrel',('matched_ctrl_orig','matched_ctrl_edit'))]:
                        d=full if raw else folder;pref='test_d0_' if raw else '';col=key+'__pred4' if raw else key
                        with np.load(d/(pref+pair[0]+'.npz')) as o,np.load(d/(pref+pair[1]+'.npz')) as v:
                            assert np.array_equal(o['row_id'],v['row_id'])
                            both=(o[col]==o['answer_ids'])&(v[col]==v['answer_ids'])
                            if metric=='key':points.append(dict(seed=s,arm=arm,alpha=alpha,rare_key=both[o['frequency']==1].mean(),wiki_delta=costs.mean(),within_budget=costs.mean()<=.05))
                            for f in range(4):
                                mask=(o['frequency']==1)&(o['family_id']==f)
                                result.append(dict(seed=s,arm=arm,alpha=alpha,metric=metric,group=f,value=both[mask].mean()))
    df=pd.DataFrame(result);summary=[]
    for (arm,alpha,metric),block in df.groupby(['arm','alpha','metric']):
        grid=block.pivot(index='seed',columns='group',values='value').to_numpy()
        summary.append(dict(arm=arm,alpha=alpha,metric=metric,**summarize(grid,'domain' if metric=='wiki' else 'family')))
    df.to_csv(OUT/'retention_frontier_raw.csv',index=False)
    pd.DataFrame(points).to_csv(OUT/'retention_frontier_seed.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'retention_frontier_ci.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--clean',action='store_true');args=p.parse_args()
    if args.clean:
        r=Path('/data/250010109/MoE_Router/experiments/1203_e04_efficiency')
        os.environ.update(E04_QWEN_DATA_DIR=str(r/'data_qwen_balanced_people'),E04_QWEN_OUT_DIR=str(r/'results/qwen_balanced_people'),
            E04_ANALYSIS_QWEN=str(r/'results/qwen_balanced_people'),E04_ANALYSIS_DEST=str(r/'results/qwen_balanced_people/analysis'))
    if args.seed is None:aggregate()
    else:score(args.seed)
