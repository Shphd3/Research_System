"""Bidirectional patches on the qualified real lower branch of all three trained models."""
import pandas as pd,numpy as np
from b_report import paired
from b_panels import B,SEEDS
def main():
    rows=[];r=[]
    for s in SEEDS:
        p=pd.read_csv(B/f'weather_dual06_{s}_patches.csv');p=p[p.logic_flips==1].copy()
        key=['id','direction','probe','edit'];groups=p.groupby(key+['method']).delta_to_donor_gold.mean().unstack().reset_index()
        groups['seed']=s;groups['story']=groups.id.str[-2:].astype(int)%32;rows.append(groups)
        q=pd.read_csv(B/f'weather_dual06_{s}_SAE_domain_transfer.csv');q['seed']=s;q['story']=q.id.str[-2:].astype(int)%32;r.append(q)
    p=pd.concat(rows);results=[]
    for (probe,edit),q in p.groupby(['probe','edit']):
        for method in ('irrelevant','random'):
            a=q.copy();a['gain']=a.related-a[method];v,lo,hi=paired(a,'story','gain')
            results.append(dict(probe=probe,edit=edit,measure='related_minus_'+method,n=a.id.nunique(),mean=v,lo=lo,hi=hi))
    q=pd.concat(r)
    for field in ['relative_sse','l0']:
        v,lo,hi=paired(q,'story',field);results.append(dict(measure=field,mean=v,lo=lo,hi=hi))
    pd.DataFrame(results).to_csv(B/'weather_trained_dual_ci.csv',index=False)
if __name__=='__main__':main()
