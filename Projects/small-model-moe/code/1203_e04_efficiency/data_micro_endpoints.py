"""Check every confirmed micro cohort against raw fixed-model predictions and paired bootstrap results."""
import csv

import numpy as np
from data_control_sources import RUN,OUTPUT,write_rows,write_json


GROUPS=('G1','G2','G3','G4','G5gate','G6oracle','G6gate')
SEEDS=(17,29,43)
SCOPES={'key':('orig','key_edit'),'ordinary_irrel':('orig','irrel_edit'),'exact_irrel':('matched_ctrl_orig','matched_ctrl_edit')}
METS=('orig','key','dual','u','u4','y_true_u','unrestricted_y','unrestricted_dual','all16_y','loss_y')


def rows(path):
    with path.open() as f:return list(csv.DictReader(f))


def per_groups(x,k):
    success=x['pred']==x['gold'];edit=k['pred']==k['gold']
    full=x['vocab_pred']==x['answer_ids'];full_edit=k['vocab_pred']==k['answer_ids']
    use=[success,edit,success&edit,x['u_pred']==x['u_gold'],x['u4_pred']==x['u_gold4'],x['y_gold_u']==x['gold'] if 'y_gold_u' in x else None,
         full,full&full_edit,x['pred16']==4*x['family']+x['gold'],-x['gold_logprob'].astype(float)]
    dual_u=(x['u_pred']==x['u_gold'])&(k['u_pred']==k['u_gold'])
    strict=(dual_u&success&edit,dual_u&full&full_edit)
    for f in range(4):
        for group,mask in [('all',x['family']==f),('high',(x['family']==f)&(x['freq']==16)),('rare',(x['family']==f)&(x['freq']==1))]:
            for key,val in zip(METS,use):
                if val is not None:yield group,f,key,float(val[mask].mean())
            for key,val in zip(('both_real_hops_four','both_real_hops_full'),strict):
                yield group,f,key,float(val[mask].mean())


def audit(split):
    base=RUN/'results'/split;aggregate=base/'analysis/paired_endpoint.csv'
    arms=(*GROUPS,'G1plain') if split=='micro' else GROUPS
    raw={};out=[];max_difference=0.
    for arm in arms:
        for s,seed in enumerate(SEEDS):
            condition=arm+'bind' if split=='micro_pilot' else arm
            path=base/f'{condition}_{seed}'
            assert (path/'complete.json').is_file()
            for dist in (0,128,256):
                for scope,(v1,v2) in SCOPES.items():
                    with np.load(path/'predictions'/f'{v1}_{dist}.npz') as o,np.load(path/'predictions'/f'{v2}_{dist}.npz') as e:
                        assert np.array_equal(o['row_id'],e['row_id']) and len(o['row_id'])==4096
                        for group,f,metric,value in per_groups(o,e):
                            v=raw.setdefault((arm,f'{scope}_{dist}',group,metric),np.full((3,4),np.nan))
                            v[s,f]=value
    rng=np.random.default_rng(120304);seeds=rng.integers(3,size=(1000,3));families=rng.integers(4,size=(1000,4))
    sb=np.stack([(seeds==i).sum(1) for i in range(3)],1);fb=np.stack([(families==i).sum(1) for i in range(4)],1)
    official=rows(aggregate);assert len(official)>0
    for z in official:
        arm=z['arm'];scope=z['scope'];group=z['group'];metric=z['metric'];ref=z['baseline']
        data=raw[arm,scope,group,metric];assert np.isfinite(data).all()
        if ref:data=data-raw[ref,scope,group,metric]
        bs=np.einsum('rs,rf,sf->r',sb,fb,data)/12
        got=np.r_[data.mean(),np.quantile(bs,[.025,.975])];saved=np.array([float(z[k]) for k in ('mean','lo','hi')])
        delta=float(np.max(np.abs(got-saved)));max_difference=max(max_difference,delta)
        # Saved intra-family FP32 log-probability means may differ slightly from an FP64 audit.
        assert np.allclose(got,saved,atol=1.5e-5 if metric=='loss_y' else 1e-12,rtol=0),(split,z,got,saved)
        if metric in ('dual','unrestricted_dual') and group in ('rare','high') and scope.startswith('key_'):
            out.append(dict(cohort=split,arm=arm,control=ref,scope=scope,group=group,metric=metric,independent_mean=float(got[0]),low95=float(got[1]),high95=float(got[2])))
    for arm in arms:
        for dist in (0,128,256):
            for g in ('rare','high'):
                for m in ('both_real_hops_four','both_real_hops_full'):
                    data=raw[arm,f'key_{dist}',g,m]
                    for ref in ([None,'G2','G3','G6oracle'] if arm=='G4' else [None,'G6gate'] if arm=='G5gate' else [None]):
                        v=data if ref is None else data-raw[ref,f'key_{dist}',g,m]
                        bb=np.einsum('rs,rf,sf->r',sb,fb,v)/12;lo,hi=np.quantile(bb,[.025,.975])
                        out.append(dict(cohort=split,arm=arm,control=ref or '',scope=f'key_{dist}',group=g,metric=m,independent_mean=float(v.mean()),low95=float(lo),high95=float(hi)))
    return out,dict(split=split,paired_bootstrap_records=len(official),max_abs_error=max_difference,raw_scored_runs=len(arms)*3)


def main():
    records=[];cert=[]
    for split in ('micro','micro_pilot','micro_blind'):
        if split=='micro_blind':assert (RUN/'results/micro_blind/weights_seal.json').is_file()
        data,evidence=audit(split);records+=data;cert.append(evidence)
    write_rows(OUTPUT/'micro_endpoint_recount.csv',records)
    write_json(OUTPUT/'micro_endpoint_replay.json',dict(cohorts=cert,paired_replicates=1000,cells_per_point='three trained seeds times four answer families',
        metrics=list(METS),supplement='both_real_hops_full is the fraction for which both orig and key have the correct intermediate AND final output as unrestricted top-1; four-choice analog uses full-vocabulary u and four-way y',
        views='orig, necessary change, unrelated change, exactly matched original and unrelated, ×0/128/256 additional tokens'))
    print(cert)


if __name__=='__main__':main()
