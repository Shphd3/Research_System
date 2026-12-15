"""Measure frequencies and pair dependence on the frozen native-token panels."""
import csv
import sys

import numpy as np

from cluster_config import FIGURES, GROUPS, N_POS, PANEL, PRIOR, RUN
sys.path.insert(0,str(PRIOR))
from group_frequency import loss, predictions

DEFINITIONS=('or','energy10','top1')


def export(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.csv')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def panel(split):
    with np.load(RUN/f'qwen35_{split}.npz') as f:
        return f['docs'],f['j'].reshape(-1,50),f['v'].reshape(-1,50)


def aggregate(panel_arrays, labels, k):
    docs,ids,coeff=panel_arrays
    shared,group=labels['shared'],labels['token_ppmi']
    total,common,common_tokens=0,0,0
    energy,common_energy,unassigned_energy=0.,0.,0.
    hits={m:np.empty((len(ids),k),bool) for m in DEFINITIONS}
    minimum=np.zeros(len(ids),np.uint8)
    totals=np.zeros(k)
    for i in range(0,len(ids),8192):
        chunk=slice(i,min(i+8192,len(ids)))
        f,v=ids[chunk],coeff[chunk]
        active=v!=0
        q=np.square(v,dtype=np.float64)
        c=shared[f]&active
        g=group[f]
        valid=(g>=0)&active
        assert not np.any(c&valid)
        total+=int(active.sum())
        common+=int(c.sum())
        common_tokens+=int(c.any(axis=1).sum())
        energy+=q.sum()
        common_energy+=q[c].sum()
        unassigned_energy+=q[active&~(c|valid)].sum()
        tokens=np.broadcast_to(np.arange(len(f))[:,None],f.shape)[valid]
        address=tokens*k+g[valid]
        e=np.bincount(address,weights=q[valid],minlength=len(f)*k).reshape(-1,k)
        sums=e.sum(axis=1)
        occupied=sums>0
        hits['or'][chunk]=e>0
        hits['energy10'][chunk]=occupied[:,None]&(e>=.1*sums[:,None])
        top=hits['top1'][chunk]
        top[:]=False
        top[np.flatnonzero(occupied),e[occupied].argmax(axis=1)]=True
        cumulative=np.sort(e[occupied],axis=1)[:,::-1].cumsum(axis=1)
        minimum[chunk][occupied]=(cumulative<.8*sums[occupied,None]).sum(axis=1)+1
        totals+=e.sum(axis=0)
    assert np.isclose(energy,common_energy+unassigned_energy+totals.sum(),rtol=2e-13)
    assert np.all(minimum<=k) and (hits['top1'].sum(1)==(minimum>0)).all()
    return hits,minimum,totals/totals.sum(),dict(tokens=len(ids),docs=len(docs),total_events=total,common_events=common,
        common_event_share=common/total,common_energy_share=common_energy/energy,
        common_token_hit_rate=common_tokens/len(ids),common_features=int(shared.sum()),
        noncommon_unassigned_energy_share=unassigned_energy/(energy-common_energy),
        unassigned_eligible_features=int(np.sum(labels['eligible']&(group<0))),
        no_assigned_energy_tokens=int((minimum==0).sum()))


def source_bootstrap(docs):
    with (PANEL/'documents.csv').open() as f:
        index={int(r['doc']):r['source'] for r in csv.DictReader(f) if r['split']=='fresh'}
    sources=np.array([index[int(doc)] for doc in docs])
    w=np.zeros((1000,len(docs)),np.float32)
    rng=np.random.default_rng(120340)
    for source in sorted(set(sources)):
        ids=np.flatnonzero(sources==source)
        w[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=len(w))
    assert np.all(w.sum(axis=1)==len(docs))
    return w/len(docs)


def intervals(w,x):
    return np.percentile(w @ x, [2.5,97.5],axis=0)


def frequency(k,definition,train,test,energy_share,top1,boot):
    build=train.sum(axis=0)
    order=np.lexsort((np.arange(k),-build))
    rate=test.mean(axis=0)[order]
    q,p=predictions(build[order],len(train))
    doc_rates=test.reshape(-1,N_POS,k).mean(axis=1)[:,order]
    lo,hi=intervals(boot,doc_rates)
    z=loss(doc_rates,q['zipf']).mean(axis=1)
    e=loss(doc_rates,q['exponential']).mean(axis=1)
    lo_gap,hi_gap=intervals(boot,z-e)
    summary=dict(groups=k,definition=definition,tokens=len(test),alpha=p['zipf_decay'],
                 zipf_amplitude=p['zipf_amplitude'],exponential_amplitude=p['exponential_amplitude'],
                 exponential_decay=p['exponential_decay'],zipf_nll=z.mean(),exp_nll=e.mean(),delta_nll=(z-e).mean(),
                 delta_low=lo_gap,delta_high=hi_gap,max_min_ratio=rate.max()/rate.min() if rate.min()>0 else np.inf,min_rate=rate.min(),max_rate=rate.max())
    freqs=[]
    for j,g in enumerate(order):
        freqs.append(dict(groups=k,definition=definition,rank=j+1,group_id=g,build_hits=build[g],
                          heldout_hits=int(test[:,g].sum()),heldout_rate=rate[j],heldout_low=lo[j],heldout_high=hi[j],
                          zipf_p=q['zipf'][j],exp_p=q['exponential'][j],pooled_specialized_energy_share=energy_share[g],
                          top1_rate_all_tokens=top1[g]))
    return summary,freqs,order


def overlaps(k, definition, active, order):
    count=len(active)
    p=active.mean(0)
    matrix=active.astype(np.float32)
    a,b=np.triu_indices(k,k=1)
    co=(matrix.T@matrix)[a,b].astype(np.float64)/count
    expected=p[a]*p[b]
    lift=np.divide(co,expected,out=np.full_like(co,np.nan),where=expected>0)
    scale=np.sqrt(expected*(1-p[a])*(1-p[b]))
    phi=np.divide(co-expected,scale,out=np.full_like(co,np.nan),where=scale>0)
    rank=np.empty(k,int)
    rank[order]=np.arange(1,k+1)
    tier=np.full(len(a),'other',dtype='<U10')
    first,second=rank[a],rank[b]
    high1,high2=(v<=k//4 for v in (first,second))
    low1,low2=(v>k*3//4 for v in (first,second))
    tier[high1&high2]='high_high'
    tier[low1&low2]='low_low'
    tier[(high1&low2)|(low1&high2)]='high_low'
    pair=[dict(groups=k,definition=definition,group_a=int(x),group_b=int(y),rank_a=rank[x],rank_b=rank[y],
               heldout_tokens=count,p_a=p[x],p_b=p[y],joint=j,independent_joint=u,lift=l,phi=f,tier=t)
          for x,y,j,u,l,f,t in zip(a,b,co,expected,lift,phi,tier)]
    bands=[]
    for t in ('high_high','low_low','high_low'):
        use=tier==t
        l,h=np.nanpercentile(lift[use],[25,75])
        bands.append(dict(groups=k,definition=definition,tier=t,pairs=int(use.sum()),median_lift=np.nanmedian(lift[use]),
                          lift_p25=l,lift_p75=h,min_lift=np.nanmin(lift[use]),max_lift=np.nanmax(lift[use]),
                          median_phi=np.nanmedian(phi[use])))
    return pair,bands,float(np.nanmedian(np.abs(phi))),float(np.nanmax(np.abs(phi)))


def run():
    build,fresh=panel('build'),panel('fresh')
    assert len(build[0])==len(fresh[0])==16384 and not np.intersect1d(build[0],fresh[0]).size
    w=source_bootstrap(fresh[0])
    frequencies,fits,pairs,tiers,overlap_summary,common_results=[],[],[],[],[],[]
    energy_rows=[]
    for k in GROUPS:
        with np.load(RUN/'routing'/f'groups{k}'/'qwen35_labels.npz') as f:
            labels=dict(f)
        assert np.array_equal(build[0],labels['discovery_docs']) and np.array_equal(fresh[0],labels['holdout_docs'])
        bh,_,_,bc=aggregate(build,labels,k)
        fh,min80,share,fc=aggregate(fresh,labels,k)
        assert np.isclose(share.sum(),1)
        for split,r in (('build',bc),('fresh',fc)):
            common_results.append(dict(groups=k,split=split,**r))
        top1=fh['top1'].mean(axis=0)
        for g in range(k):
            energy_rows.append(dict(groups=k,group_id=g,pooled_specialized_energy_share=share[g],
                               top1_rate_all_tokens=top1[g],or_rate_all_tokens=fh['or'][:,g].mean()))
        for method in DEFINITIONS:
            fit,freq,order=frequency(k,method,bh[method],fh[method],share,top1,w)
            fits.append(fit)
            frequencies.extend(freq)
            pair,band,medphi,maxphi=overlaps(k,method,fh[method],order)
            pairs.extend(pair)
            tiers.extend(band)
            groups=fh[method].sum(1)
            overlap_summary.append(dict(groups=k,definition=method,mean_hits=groups.mean(),
               fraction_at_least_two=(groups>=2).mean(),mean_k80=min80.mean(),median_k80=np.median(min80),
               median_abs_phi=medphi,max_abs_phi=maxphi))
            print(k,method,'alpha/Delta',fit['alpha'],fit['delta_nll'],
                  'hits/k80',groups.mean(),min80.mean(),flush=True)
        np.savez_compressed(RUN/f'energy_overlap_groups{k}.npz', docs=fresh[0],energy_hits=fh['energy10'],k80=min80)
    for name,data in [('03_frequency_fits.csv',fits),('03_cluster_frequency_distribution.csv',frequencies),
                      ('03_common_shares.csv',common_results),('03_specialized_energy_shares.csv',energy_rows),('02_cluster_independence.csv',pairs),
                      ('02_lift_by_frequency_tier.csv',tiers),('02_cluster_counts.csv',overlap_summary)]:
        export(FIGURES/name,data)


if __name__=='__main__':
    run()
