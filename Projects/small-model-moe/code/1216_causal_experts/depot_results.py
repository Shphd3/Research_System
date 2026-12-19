"""D8 equal-world averages with checks against row-wise predictions and checkpoint records."""
from util import *
import csv

def read(w):
    group=ROOT/f'd8_w{w}'
    audit=ROOT/f'd8_w{w}_eval_swap'
    for src in [audit,group]:
        assert all(sha(src/k)==v for k,v in json.load(open(src/'manifest.json'))['files'].items())
    res=json.load(open(audit/'swap.json'))
    rows=[]
    for arm,r in res.items():
        tag=f's{1800+w}_{arm}'
        m=json.load(open(group/tag/'metrics.json'))
        assert (m['seed']==1800+w and m['checkpoint']['tokens']==m['budget']==m['tensorboard']['last_token'])
        b=r['baseline']
        z=np.load(audit/(tag+'_pred.npz'))
        good=z['pred']==z['answer']
        mask=z['task'][::2]==4
        assert mask.sum()==1024 and len(good)==7680
        hits=int((good[::2]&good[1::2])[mask].sum())
        assert hits/1024==b['hard_change']['pair']
        row=dict(world=w,arm=arm,params=m['params'],targets=m['budget'],steps=m['updates'],
                 tps=m['tokens_per_second'],train_sec=m['train_seconds'],peak_GB=m['peak_GB'],
                 hits=hits,n=1024,pair=b['hard_change']['pair'],hard=b['hard_change']['acc'],common=b['common']['acc'],
                 hard_default=b['hard_default']['pair'],regular=b['rare_change']['pair'],default=b['rare_default']['pair'],
                 nll=b['nll'],restore=r['base_defaults_hard'],off_high=r['base_high'],hard_ce=b['hard_change']['nll'])
        if 'answers' in r:
            z=np.load(audit/(tag+'_graft.npz'))
            for k in ('same','other','same_shape_only','other_shape_only','uniform','hard_top','rotate','off','self'):
                assert (z[k]==z['answer']).mean()==r['answers'][k]['original']
                row[k]=r['answers'][k]['original']
            row['follow']=r['answers']['other']['donor_rule']
            assert row['follow']==(z['other']==z['other_target']).mean()
        rows.append(row)
    for key in ['stream_sha256','trunk_sha256','budget','updates']:
        assert len({json.load(open(p))[key] for p in group.glob('s*/metrics.json')})==1
    return rows

def summarize():
    rows=[r for w in range(11,19) for r in read(w)]
    assert len(rows)==56
    out=ROOT/'d8_summary'
    out.mkdir()
    sm={}
    def array_stat(x):
        return dict(mean=float(x.mean()),sd=float(x.std(ddof=1)),lo=float(x.min()),hi=float(x.max()))
    for arm in sorted(set(r['arm'] for r in rows)):
        keep=[r for r in rows if r['arm']==arm]
        assert len(keep)==8
        sm[arm]={k:array_stat(np.array([r[k] for r in keep])) for k in keep[0] if k not in ('arm','world')}
        print(arm,[round(r['pair']*100,1) for r in keep],*[k+' '+str(round(sm[arm][k]['mean'],5)) for k in
              ['pair','common','restore','same','follow','uniform','hard_top','nll','train_sec'] if k in sm[arm]])
    shutil.copy(HERE/'depot_results.py',out/'depot_results.py')
    save(out/'summary.json',sm)
    with (out/'worlds.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(max(rows,key=len)));writer.writeheader();writer.writerows(rows)
    seal(out,dict(kind='D8 summary',replications='8 independent synthetic worlds'))
if __name__=='__main__':summarize()
