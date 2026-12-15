"""Paired endpoint, rule selectivity and language retention from archived Qwen counts."""
from pathlib import Path
from itertools import permutations
import numpy as np
import pandas as pd
from thresholds import bootstrap_indices
from paired_efficiency import ARMS, SEEDS, OUT, Q
SEED,FAMILY,DOMAIN=bootstrap_indices()
PAIRS=[('oracle','shared'),('oracle','random_oracle'),('oracle','readout'),('gate','shared'),('gate','random_gate'),('gate','oracle')]
LEAVES=list(permutations(range(4)))

def summarize(values, dimension='family'):
    values=np.asarray(values,dtype=float)
    fi=DOMAIN if dimension=='domain' else FAMILY
    if values.shape!=(3,9 if dimension=='domain' else 4):raise ValueError(values.shape)
    draw=values[SEED[:,:,None],fi[:,None,:]].mean((1,2))
    lo,hi=np.quantile(draw,[.025,.975])
    return dict(value=values.mean(),lo95=lo,hi95=hi,paired_draws=len(draw))

def endpoint():
    df=pd.read_csv(Q/'checkpoint_metrics.csv')
    data=df[(df['split']=='test')&(df.step==600)]
    rows=[]
    for (view,dist,freq),block in data.groupby(['variant','distance','frequency']):
        if view not in ('orig','key_edit','matched_ctrl_edit','irrel_edit'):continue
        for scope,correct in [('four','correct'),('full_vocab','correct_full_vocab'),('sixteen','correct16')]:
            key=correct.replace('correct','both_correct',1) if view!='orig' else correct
            by={}
            for arm,sub in block.groupby('arm'):
                ordered=sub.set_index(['seed','family']).sort_index()
                assert len(ordered)==12 and (ordered.n==256).all()
                by[arm]=(ordered[key]/ordered.n).to_numpy().reshape(3,4)
            info=dict(view=view,distance=dist,frequency=freq,scope=scope,n_per_seed=1024)
            for a in ('course',*ARMS):rows.append(dict(**info,arm=a,minus='',**summarize(by[a])))
            for a,b in PAIRS:rows.append(dict(**info,arm=a,minus=b,**summarize(by[a]-by[b])))
    pd.DataFrame(rows).to_csv(OUT/'qwen_endpoint_paired.csv',index=False)

def routing():
    data=pd.read_csv(Q/'routing_counts.csv')
    data=data[(data.split=='test')&(data.distance==0)&(data.arm.isin(['gate','random_gate','random_oracle','oracle']))]
    family_rows=[];values=[]
    for (step,arm),one in data.groupby(['step','arm']):
        for seed,doc in one.groupby('seed'):
            mats={}
            for freq,sub in doc.groupby('frequency'):
                table=sub.pivot(index='family',columns='leaf',values='count').to_numpy()
                mats[freq]=table/table.sum(1,keepdims=True)
            high=(mats[16]+mats[8])/2
            for f in range(4):
                rare=mats[1][f];same=float(rare@high[f]);other=float(rare@np.delete(high,f,axis=0).mean(0))
                family_rows.append(dict(step=step,arm=arm,seed=seed,family=f,high_to_rare_same_leaf=same,other_to_rare_same_leaf=other,selectivity=same-other))
            # Match leaf identities using the high-frequency predictions only, apply unchanged to rare data.
            best=max(LEAVES,key=lambda p:sum(high[k,p[k]] for k in range(4)))
            for f in range(4):family_rows[-4+f]['rare_matched_family_accuracy']=mats[1][f,best[f]]
    low=pd.DataFrame(family_rows)
    low.to_csv(OUT/'qwen_router_generalization_counts.csv',index=False)
    for (step,arm),b in low.groupby(['step','arm']):
        for key in ('high_to_rare_same_leaf','other_to_rare_same_leaf','selectivity','rare_matched_family_accuracy'):
            m=b.pivot(index='seed',columns='family',values=key).to_numpy()
            values.append(dict(step=step,arm=arm,measure=key,**summarize(m)))
    pd.DataFrame(values).to_csv(OUT/'qwen_router_generalization.csv',index=False)

def wiki():
    d=pd.read_csv(Q/'wiki_by_domain.csv')
    d=d[(d.split=='test')&(d.step==600)]
    rows=[];matrix={}
    for arm,v in d.groupby('arm'):
        t=v.set_index(['seed','domain']).sort_index()
        assert (t.n==1536).all()
        matrix[arm]=(t.delta_nll_sum/t.n).to_numpy().reshape(3,9)
        rows.append(dict(arm=arm,minus='frozen_native',**summarize(matrix[arm],'domain')))
    for a,b in PAIRS:rows.append(dict(arm=a,minus=b,**summarize(matrix[a]-matrix[b],'domain')))
    pd.DataFrame(rows).to_csv(OUT/'qwen_wiki_paired.csv',index=False)
if __name__=='__main__':
    endpoint();routing();wiki()
