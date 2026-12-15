"""Fixed-document/seed uncertainty of position-only diagnostic on the historical panel."""
import pandas as pd
import numpy as np
from micro_panel import ROOT
from micro_results import bci,decode_piece
from data_panel import load_text,OPTIONS

BASE=ROOT/'results/micro_pilot'

def finish():
    files=list(BASE.glob('G2bind_*/long_distance_reader.csv'))
    if len(files)!=3:return False
    data=pd.concat(pd.read_csv(p) for p in files)
    keys=['seed','row_id','family','frequency','extra_distance','query_position_shift','intermediate']
    a=data[data.view=='orig'].set_index(keys).copy();b=data[data.view=='key_edit'].set_index(keys)
    a['key_dual']=a.correct_y&b.correct_y;a.reset_index(inplace=True)
    metrics=['correct_u','correct_y','key_dual','true_source_mass_u','true_source_mass_y']
    rows=[];contrasts=[]
    for (distance,shift,inter),q in a.groupby(['extra_distance','query_position_shift','intermediate']):
        unit=q.groupby(['seed','family'])[metrics].mean().reset_index()
        for m in metrics:
            vv=unit.pivot(index='seed',columns='family',values=m).to_numpy();v=bci(vv)
            if v is not None:rows.append(dict(distance=distance,shift=shift,intermediate=inter,metric=m,mean=v[0],lo=v[1],hi=v[2]))
        if distance and shift<0:
            for control in (0,distance):
                other=a[(a.extra_distance==distance)&(a.query_position_shift==control)&(a.intermediate==inter)]
                s=other.groupby(['seed','family'])[metrics].mean();diff=unit.set_index(['seed','family'])[metrics]-s
                for m in metrics:
                    ci=bci(diff[m].unstack().to_numpy())
                    if ci:contrasts.append(dict(distance=distance,intermediate=inter,back_shift=shift,control_shift=control,metric=m,mean=ci[0],lo=ci[1],hi=ci[2]))
    by_seed=a[a.intermediate=='self'].groupby(['seed','extra_distance','query_position_shift']).agg(n=('key_dual','size'),key_dual_correct=('key_dual','sum'),u_correct=('correct_u','sum'),y_correct=('correct_y','sum')).reset_index()
    by_seed.to_csv(BASE/'analysis/long_distance_reader_by_seed.csv',index=False)
    x=a[(a.extra_distance==256)&(a.intermediate=='self')].pivot(index=['seed','row_id','family'],columns='query_position_shift',values='key_dual')
    eligibility=((~x[0])&x[-256]&(~x[256])).groupby(['row_id','family']).sum().reset_index(name='responding_seeds')
    selected=eligibility[eligibility.responding_seeds>=2].sort_values('row_id').groupby('family').head(1)
    docs=load_text('test');cases=[]
    for row in selected.itertuples():
        for seed in (17,29,43):
            for v in ('orig','key_edit'):
                sub=data[(data.seed==seed)&(data.row_id==row.row_id)&(data.view==v)&(data.extra_distance==256)&(data.intermediate=='self')].set_index('query_position_shift')
                with np.load(BASE/f'G2bind_{seed}'/'predictions'/f'{v}_256.npz') as z:
                    i=row.row_id;d=docs[i];f=row.family;log=z['scores_four'][i].astype(float);pr=np.exp(log-log.max());pr/=pr.sum()
                    cases.append(dict(row_id=i,id=d['id'],seed=seed,family=f,view=v,question=d['question'],source_text_with_no_filler=d['versions'][v]['text'],gold_u=d['u'],
                        native_generated_u=decode_piece(z['u_pred'][i]),native_prediction=OPTIONS[f][z['pred'][i]],gold_y=OPTIONS[f][z['gold'][i]],
                        native_gold_probability4=pr[z['gold'][i]],native_correct=sub.loc[0,'correct_y'],back_correct=sub.loc[-256,'correct_y'],forward_correct=sub.loc[256,'correct_y'],
                        native_source_mass=sub.loc[0,'true_source_mass_y'],back_source_mass=sub.loc[-256,'true_source_mass_y'],forward_source_mass=sub.loc[256,'true_source_mass_y'],
                        selection='Lowest row ID per family among fixed diagnostics with loss under native/wrong-way and recovery under backward query shift in two or more seeds.'))
    pd.DataFrame(cases).to_csv(BASE/'analysis/long_distance_reader_examples.csv',index=False)
    pd.DataFrame(rows).to_csv(BASE/'analysis/long_distance_reader_ci.csv',index=False)
    pd.DataFrame(contrasts).to_csv(BASE/'analysis/long_distance_reader_paired.csv',index=False)
    return True

if __name__=='__main__':print('three complete audits:',finish())
