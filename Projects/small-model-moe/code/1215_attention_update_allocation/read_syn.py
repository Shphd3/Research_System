"""Paired-world statistical reduction. No aggregation over rows as if they were independent seeds."""
import csv, json,itertools,collections,sys
from pathlib import Path
import numpy as np
from read_real import read,write,ROOT,DEFS
OUT=ROOT/'synthetic_results'
OUT.mkdir(exist_ok=True)
TAGS=['old','tail','macro_acc','old_acc','unseen','unseen_acc','unseen_old','unseen_old_acc','general','weighted_tail','first10','last10',
      'gate_self','gate_cross','gate_samejob','min_load','max_load']
def reduce_run(p):
    x=read(p)
    q=x['hist']
    assert x['tokens']==688128 and x['steps']==768 and x['warm_tokens']==229376
    assert [y['step']for y in q]==list(range(64,769,64))
    assert len(x['actual'])==49
    assert np.isfinite(x['mean_loss']) and np.isfinite(x['total_move']) and (p.parent/'final.pt').stat().st_size>1000
    assert x['init']['old_acc']>=.95
    if 'mechanism' in x:
        m=np.array(x['mechanism'])
        assert np.isfinite(m).all()
    ok=[row['macro_acc']>=.7 and row['old_acc']>=.95 for row in q]
    assert x['confirm']==next((q[j]['tokens'] for j in range(1,len(q))if ok[j] and ok[j-1]),None)
    labels=['seed','block','form','definition','mode','lr','tokens','confirm','parameter_count','trainable','wall','train_s','total_move','mean_loss']
    row={k:x[k] for k in labels}
    row['run']=p.parent.name
    row['common_init']=x['init']['old_acc']
    row['zero_shot']=x['init']['macro_acc']
    row['actual_avg_norm']=x['total_move']/x['steps']
    for st,k in [('mix',q[-3]),('end',q[-1])]:
        row.update({f'{st}_{a}':k.get(a,None) for a in TAGS})
    row['replay_delta']=q[-1]['tail']-q[-3]['tail']
    row['loss_area']=np.mean([r['tail'] for r in q[:10]])
    row['mean_X']=float(m[:,5].mean())if 'mechanism'in x else None
    row['mean_dispersion']=float(m[:,6].mean())if 'mechanism'in x else None
    row['alpha_end']=float(m[-1,0]) if x['mode']=='learn' else None
    row['realization']=x.get('relative_realization_max')
    ys=[]
    for v in q:
        ys.append(dict(seed=x['seed'],run=row['run'],tokens=v['tokens'],step=v['step'],**{k:v.get(k) for k in TAGS}))
    return row,ys
def aggregate(rows):
    vals=[]
    for k in sorted(set(row['run']for row in rows)):
        arms=[x for x in rows if x['run']==k]
        r=arms[0]
        base={h:r[h]for h in ['run','block','form','definition','mode','lr','parameter_count','trainable','tokens']}
        base.update(worlds=len(arms),successes=len([x for x in arms if x['confirm'] is not None]),confirmed='|'.join(str(x['confirm'] or '-')for x in arms))
        for title in ['train_s','wall','total_move','mean_loss','common_init','zero_shot','actual_avg_norm',
                      *[f'{a}_{b}'for a in ['mix','end']for b in TAGS],'replay_delta','loss_area','mean_X','mean_dispersion','alpha_end','realization']:
            v=[x[title]for x in arms]
            base[title]=np.mean(v) if None not in v else None
        base['worst_tail']=max(x['end_tail']for x in arms)
        base['best_tail']=min(x['end_tail']for x in arms)
        vals.append(base)
    return vals
def panel(src,expected):
    assert (src/'DONE').exists()
    rows,curves=[],[]
    start=[]
    for f in sorted(src.glob('seed*/pre/manifest.json')):
        m=read(f)
        seed=m['seed']
        paths=sorted(f.parent.parent.glob('*/result.json'))
        assert len(paths)==expected,(f.parent,len(paths))
        exposure=np.array(m['exposures'])[m['rare']]
        assert exposure.sum()==1024
        start.append(dict(seed=seed,stream=m['stream'],bank=m['bank'],rare_total=int(exposure.sum()),min_count=int(exposure.min()),max_count=int(exposure.max()),
                          never=int(sum(exposure==0)),median=float(np.median(exposure))))
        for p in paths:
            r,y=reduce_run(p)
            rows.append(r)
            curves.extend(y)
    name=src.name
    assert len(start)==4
    assert len({x['stream']for x in start})==len(start)
    write(OUT/f'{name}_seeds.csv',start)
    write(OUT/f'{name}_arms.csv',rows)
    write(OUT/f'{name}_curves.csv',curves)
    agg=aggregate(rows)
    write(OUT/f'{name}_mean.csv',agg)
    print(src.name,len(rows),'mean_ce',np.mean([r['mean_loss']for r in rows]),'updates',len(rows)*768)
    return rows,agg
def key_pairs(rows):
    paired=[]
    for block in ['o','q']:
        for d in ['ALL',*DEFS]:
            ds=DEFS[:4]if d=='ALL' else [d]
            for mode in ['a1','equal','shrink','mid','learn','half','cmatch']:
                deltas=[]
                for seed in range(12151,12155):
                    def pick(m):
                        r=[a for a in rows if a['seed']==seed and a['block']==block and a['form']=='split' and a['definition'] in ds and a['mode']==m]
                        assert len(r)==len(ds)
                        return np.mean([[x[k]for k in ('end_tail','end_old','end_general','mix_tail','end_macro_acc','end_unseen','replay_delta','actual_avg_norm')]for x in r],0)
                    deltas.append(pick(mode)-pick('a0'))
                a=np.array(deltas)
                m=a.mean(0)
                ok=(a[:,0]<0).all() and m[0]<=-.01 and m[1]<=.01 and m[2]<=.01
                opposite=(a[:,0]>0).all() and m[0]>=.01 and m[1]>=-.01 and m[2]>=-.01
                vals=a[np.array(list(itertools.product(range(4),repeat=4)))].mean(1)
                q=np.quantile(vals[:,0],[.025,.975])
                paired.append(dict(block=block,definition=d,rule=mode,versus='a0',
                    delta_tail=m[0],delta_old=m[1],delta_general=m[2],delta_mix=m[3],delta_accuracy=m[4],delta_unseen=m[5],
                    delta_replay=m[6],delta_norm=m[7],wins=int((a[:,0]<0).sum()),lo=q[0],hi=q[1],
                    **{f'seed{12151+i}':a[i,0]for i in range(4)},verdict='support'if ok else 'opposite' if opposite else 'insufficient'))
                if d=='ALL':print(block,mode,'delta',*[round(z,4)for z in a[:,0]],'mean',round(m[0],5),'CI',np.round(q,4))
    write(OUT/'paired.csv',paired)
if __name__=='__main__':
    drv,dev=panel(ROOT/'syndev-r2',24)
    if (ROOT/'syn-r2/DONE').exists():
        rows,agg=panel(ROOT/'syn-r2',105)
        key_pairs(rows)
        for x in sorted(agg,key=lambda x:x['end_tail']):
            if x['form']!='split' and x['definition']=='S':
                print(x['run'],*[round(x[k],5)for k in ['mix_tail','end_tail','mix_macro_acc','end_macro_acc','end_unseen','end_general','train_s']],x['successes'])
