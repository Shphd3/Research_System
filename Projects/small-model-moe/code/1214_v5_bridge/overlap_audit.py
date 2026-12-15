"""Re-identify windows using a cumulative count of violations. No ratio on censored trials."""
from overlap_only import *
import numpy as np,pandas as pd
S=Path(os.environ['SYS'])/'daily_research_reports/1214/meeting_report/v5/data'

def summary(row):
    d=row[['seed','eps','arm','start','first','confirm']].copy()
    # Original M was run on this exact batch stream. It is used only as a second comparison.
    M=pd.read_csv(B/'finite_results/per_seed.csv').query("arm=='M'")[d.columns]
    d=pd.concat((d,M),ignore_index=True)
    rows=[]
    for metric in ['first','start','confirm']:
        w=d.pivot(index=['seed','eps'],columns=['arm'],values=metric)
        for eps,g in w.groupby('eps'):
            for a in arms():
                base=g[a].to_numpy(float)
                assert len(base)==32
                for b in ['isolate','M']+(['proxy_noQ','proxy_noK','proxy_noV','proxy_noQK'] if a=='D_proxy' else []):
                    dest=g[b].to_numpy(float)
                    p=base>0;z=dest>0
                    valid=bool((p&z).all())
                    v=dict(eps=eps,measure=metric,baseline=a,treatment=b,n=32,passed_a=int(p.sum()),passed_b=int(z.sum()),both=int((p&z).sum()))
                    if valid:
                        ratios=base/dest
                        v.update(baseline_median=float(np.median(base)),treatment_median=float(np.median(dest)),
                            ratio=float(np.median(ratios)),minimum=float(min(ratios)),maximum=float(max(ratios)),
                            wins=int((dest<base).sum()),ties=int((dest==base).sum()),paired_step_saving=float(np.median(base-dest)))
                    rows.append(v)
    return pd.DataFrame(rows)

def audit(folder):
    src=B/'oneFactor1';dst=B/folder
    receipt=json.loads((src/'complete.json').read_text());assert receipt['controls']==128
    names=pd.read_csv(src/'arms.csv')
    assert len(names)==13 and not names[['qgroup','vgroup','boost']].values.any()
    assert np.ptp(names[['A','aq','av','base_eta']].values,axis=0).sum()==0
    for i,k in arms().items():
        z=names[names.arm==i]
        assert np.max(abs(z[['kq','kk','kv']].values-np.array(k)))<1e-13
    traces=[];lines=[]
    dt=np.dtype([('risk','<f8'),('public','<f8'),('id','<i4'),('clip','<i4')])
    for seed in range(121301,121333):
        th=pd.read_csv(src/f'{seed}_thresholds.csv')
        lines.append(th)
        for key,sub in th.groupby('arm'):
            assert len(sub)==14
            p=src/f'{seed}_{key}.trace';t=np.fromfile(p,dt)
            g=np.maximum.accumulate(t['public'])<=.001
            assert np.isfinite(t['risk']).all() and np.isfinite(t['public']).all() and (t['id']>0).all() and (t['id']<=90).all()
            for r in sub.itertuples():
                hit=g&(t['risk']<=r.eps)
                idx=np.flatnonzero(hit)
                bad=np.empty(len(t)+1,dtype=np.int32);bad[0]=0;np.cumsum(~hit,out=bad[1:])
                bounds=np.flatnonzero(bad[100:]==bad[:-100])
                assert (idx[0]+1 if idx.size else 0)==r.first,(key,r)
                assert (bounds[0]+1 if bounds.size else 0)==r.start,(key,r)
                assert (bounds[0]+100 if bounds.size else 0)==r.confirm
            traces.append(dict(seed=seed,arm=key,n=len(t),peak=t['public'].max(),sha=sha(p)))
    full=pd.concat(lines);tab=summary(full)
    ref=pd.read_csv(S/'v5-contrasts.csv')
    count=0
    for a,b in [('D','isolate'),('D','M'),('D_event','M'),('D_proxy','M')]:
        q=ref[(ref.control==a)&(ref.arm==b)]
        u=tab[(tab.baseline==a)&(tab.treatment==b)]
        v=q.merge(u,on=['measure','eps'],suffixes=('_pub','_count'))
        assert (v.both_pub==v.both_count).all()
        v=v[v.both_count==32]
        assert max(abs(v.ratio_pub-v.ratio_count))<1e-7
        count+=len(v)
    assert count>72
    dst.mkdir()
    for name,value in [('treatments',names),('window',full),('contrast',tab),('peak',pd.DataFrame(traces))]:
        text=value.to_csv(index=False,float_format='%.13g')
        (dst/(name+'.csv')).write_text(text)
        if name!='peak':(S/('v5-kappa-'+name+'.csv')).write_text(text)
    (dst/'verified.json').write_text(json.dumps(dict(traces=len(traces),windows=len(full),regression=count,source=sha(Path(__file__))),indent=2))
    print(tab.query("eps==.01 & measure=='start' & (treatment=='isolate' or baseline=='D_proxy')")[['baseline','treatment','ratio','wins','minimum','maximum']].round(5).to_string(index=False))
if __name__=='__main__':audit(sys.argv[1])
