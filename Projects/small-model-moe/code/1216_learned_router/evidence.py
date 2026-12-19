"""Export the registered comparisons and examples from actual trained checkpoints."""
import csv
import json
from functools import lru_cache
import numpy as np
import torch

from panels import ROOT, REPO, read
from aggregate import gather,pick,paired
from router_audit import router,bank,location,official
from diagnose import load_ratio

OUT=REPO/'daily_research_reports/1216/learned_router'
SECTIONS={'confirm_hist':'resid','confirm_other':'resid','confirm_prefix':'strong',
          'confirm_keys':'strong','confirm_stable':'strong'}


def sample(stage,seed,index):
    c=stage=='confirm_stable'
    data=read(seed,'rewire','test','robust_inputs' if c else 'prefix_inputs')
    root=ROOT/stage/f'{seed}_rewire_{index}'/'strong'
    obj=torch.load(root/'final.pt',map_location='cpu',weights_only=False)
    cfg=obj['config']
    first=np.flatnonzero(data['g']==1)[0]
    pairs=np.array([np.flatnonzero((data['h'][:,data['perm']//2!=2]==data['h'][first,data['perm']//2!=2]).all(1)
                &(data['g']==g)).item() for g in range(1,5)])
    # Every matched prefix differs only at the two selector coordinates.
    h=np.vstack([data['h'][pairs],data['style'][first]])
    assert np.array_equal(h[1],data['swap'][first])
    items=list(data['hold'])
    default=max(items,key=lambda j:len(set(data['table'][:,data['base'][j]])))
    items=[default]+[v for v in items if v!=default]
    base=data['base']
    truth=data['table'][:,base[items]].T
    frames=[]
    ar=np.load(root/'frames.npz')
    for i,step in enumerate(ar['steps']):
        params={k:ar[k][i].astype(float) for k in obj['model']}
        q=router(params,h,cfg['bias'],center=cfg.get('center'))
        preds=bank(params,base)
        frames.append(dict(step=int(step),scores=q.round(8).tolist(),answers=preds[:,items].T.tolist()))
    with np.load(root/'eval.npz') as check:
        p=np.array(frames[-1]['scores']).argmax(1)
        assert np.array_equal(p[:4],check['new'][pairs])
        assert int(p[4])==check['style'][first].argmax()
        assert np.array_equal(frames[-1]['answers'],check['pred'][:,items].T)
    assert (h[0]!=h[1]).sum()==(h[0]!=h[4]).sum()==1
    with (root.parent/'metrics.json').open() as f:
        result=json.load(f)['results']['strong']['new']
    return dict(seed=seed,init=index,h=((h+1)//2).tolist(),items=list(map(int,items)),truth=truth.tolist(),
                first=int(first),frames=frames,changed=result['tail'],matrix=result['matrix'],
                routes=result['routes'],select=int(np.where(data['perm']==4)[0][0])+1,
                irrelevant=int(np.where(data['perm']==6)[0][0])+1)


def export():
    OUT.mkdir(exist_ok=True,parents=True)
    report={}
    records=[]
    for stage,primary in SECTIONS.items():
        grouped=gather(official(stage))
        for case in sorted(set(k for k,n in grouped)):
            sets=[w for (k,n),w in sorted(grouped.items()) if k==case]
            assert len(sets)==16 and all(len(w)==4 for w in sets)
            byname={}
            for arm in sets[0][0]['train']:
                chosen=[pick(w,arm) for w in sets]
                def extract(r):
                    v=r['results'][arm]
                    d={k:v['new'][k] for k in ['tail','normal','distinct','same','different','useful',
                          'best_single','any_correct','n','correct','common_gate','bypass']}
                    d.update({k:s['tail'] for k,s in v.items() if k!='new'})
                    d.update({k+'_switch':s['switch'] for k,s in v.items() if 'switch' in s})
                    start=r['train'][arm]['trace']['0']
                    if 'error_mass' in start:
                        d['initial_error_share']=load_ratio(start)
                        d['initial_public']=start['public_rate']
                    return d
                def avg(data):
                    return {k:float(np.mean([e[k] for e in data])) for k in data[0]}
                for i,w in enumerate(sets):
                    for r in w:
                        records.append(dict(stage=stage,case=case,world=r['seed'],arm=arm,init=r['init'],
                                 by_train=int(r==chosen[i]),train_score=r['train'][arm]['select'],**extract(r)))
                allrows=[[extract(r) for r in w] for w in sets]
                selected=[extract(r) for r in chosen]
                allavg=[avg(w) for w in allrows]
                regular=[w[0] for w in allrows]
                stats={}
                for key,measure in [('single',allavg),('selected',selected),('fixed',regular)]:
                    v=avg(measure)
                    v['worlds']=[a['tail'] for a in measure]
                    v['world_min']=min(v['worlds'])
                    v['split_worlds']=sum(int(a['distinct']>=.75) for a in measure)
                    v['shuffle_ci']=paired(v['worlds'],[a['shuffle'] for a in measure]).tolist()
                    stats[key]=v
                stats.update(minimum=min(r['tail'] for w in allrows for r in w),
                         over90=sum(int(r['tail']>=.90) for w in allrows for r in w),
                         chosen=[int(r['init']) for r in chosen],
                         totals=[sum(r[k] for r in selected) for k in ('correct','n')])
                byname[arm]=stats
            for arm,stat in byname.items():
                for k in ('single','selected','fixed'):
                    stat[k]['contrast']=paired(byname[primary][k]['worlds'],stat[k]['worlds']).tolist()
            report[stage+'_'+case]=byname
    keys=dict.fromkeys(k for row in records for k in row.keys())
    with (OUT/'worlds.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(keys))
        w.writeheader()
        w.writerows(records)
    cases=[sample('confirm_prefix',622001,report['confirm_prefix_rewire']['strong']['chosen'][0]),
           sample('confirm_stable',722001,0),sample('confirm_stable',722001,3)]
    (OUT/'summary.json').write_text(json.dumps(dict(results=report,examples=cases),ensure_ascii=False,
                                          allow_nan=False,separators=(',',':'))+'\n')
    print('exported',len(records),'rows',len(cases),'examples')
    for key,stats in report.items():
        primary='resid' if 'resid' in stats else 'strong'
        r=stats[primary]
        print(key,'single/selected/fixed/min/all≥90/split',*[round(r[k]['tail'],5) for k in ('single','selected','fixed')],
                round(r['minimum'],4),r['over90'],r['single']['split_worlds'])
        if 'original' in stats:
            print('delta',stats['original']['single']['contrast'],'shuffle',r['single']['shuffle_ci'])


if __name__=='__main__':
    export()

