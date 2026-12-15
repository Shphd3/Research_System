"""Recompute matched language-budget endpoints after calibration fixed their update amplitudes."""
import json
import numpy as np
import pandas as pd
from qwen_endpoint_e04 import Q,OUT,ARMS,SEEDS,summarize,PAIRS

def run():
    records=[];detail=[];units={}
    for seed in SEEDS:
        d=Q/f'budget_{seed}'
        plan=json.loads((d/'choices.json').read_text());res=json.loads((d/'result.json').read_text())
        points=plan['points']
        if not points:
            v=Q/f'fit_{seed}/step_600/wiki_dev.npz'
            with np.load(v) as scores:
                dl={a:{'1.0':float((scores[a].astype(float)-scores['frozen_native']).mean())} for a in ARMS}
            points={'600':dict(alphas={a:1. for a in ARMS},dev_deltas=dl)}
        for k,item in points.items():
            step=int(k);conf=Q/f'confirm_{seed}'/f'step_{step:03}'
            basefile=conf/'wiki_test.npz'
            with np.load(basefile) as z:
                ref=z['frozen_native'].astype(np.float64);domains=z['domain'];weight={a:z[a] for a in ['course',*ARMS]}
            for arm,alpha in item['alphas'].items():
                if alpha is None:
                    detail.append(dict(seed=seed,step=step,arm=arm,alpha=None,dev_delta=None,test_delta=None,within_test_wiki_budget=False,comment='No grid value within development margin'))
                    continue
                if alpha in (1.,0.):nll=weight[arm if alpha==1 else 'course']
                else:
                    with np.load(d/f'step_{step:03}'/'wiki_test_amplitudes.npz') as scaled:nll=scaled[f'{arm}__a{int(100*alpha):03}']
                delta=nll.astype(float)-ref
                rows=[r for r in res['paired'] if r['arm']==arm and r['step']==step and r['variant']=='key']
                rows.sort(key=lambda x:x['family'])
                if not rows and not plan['points'] and alpha==1.:
                    with np.load(conf/'test_d0_orig.npz') as orig,np.load(conf/'test_d0_key_edit.npz') as key:
                        correct=(orig[f'{arm}__pred4']==orig['answer_ids'])&(key[f'{arm}__pred4']==key['answer_ids'])
                        for f in range(4):
                            mask=(orig['frequency']==1)&(orig['family_id']==f)
                            rows.append(dict(n=int(mask.sum()),both=int(correct[mask].sum()),test_wiki=delta.mean()))
                assert len(rows)==4 and np.allclose([r['test_wiki'] for r in rows],delta.mean(),atol=4e-6)
                detail.append(dict(seed=seed,step=step,arm=arm,alpha=alpha,dev_delta=item['dev_deltas'][arm][str(alpha)],test_delta=delta.mean(),within_test_wiki_budget=delta.mean()<=.05,comment='Chosen on development only'))
                units[seed,step,arm]=dict(key=np.array([r['both']/r['n'] for r in rows]),wiki_delta=np.array([delta[domains==d].mean() for d in range(9)]))
    pd.DataFrame(detail).to_csv(OUT/'qwen_budget_matched_points.csv',index=False)
    for step in {t for _,t,_ in units}:
        for arm,control in [(a,None) for a in ARMS]+PAIRS:
            if not all((s,step,arm) in units and (control is None or (s,step,control) in units) for s in SEEDS):continue
            for metric in ('key','wiki_delta'):
                d=np.stack([units[s,step,arm][metric]-(0 if control is None else units[s,step,control][metric]) for s in SEEDS])
                records.append(dict(step=step,arm=arm,minus=control or '',measure=metric,**summarize(d,'domain' if metric=='wiki_delta' else 'family')))
    pd.DataFrame(records,columns=['step','arm','minus','measure','value','lo95','hi95','paired_draws']).to_csv(OUT/'qwen_budget_matched_ci.csv',index=False)
if __name__=='__main__':run()
