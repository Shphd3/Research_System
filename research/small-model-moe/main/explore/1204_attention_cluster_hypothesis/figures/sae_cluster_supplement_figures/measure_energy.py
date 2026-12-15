"""Aggregate the frozen SAE coefficients without calling any model."""
import csv
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
DATA = Path('/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis')
CODE = Path('/data/250010109/Research_System/Projects/small-model-moe/code/1203_qwen_representation_hypothesis')
sys.path.insert(0, str(CODE))
from group_frequency import loss, predictions

ARMS = ('qwen3','qwen35')
GROUPS = (8,32)
DEFINITIONS = ('or','energy10','top1')


def write(name, rows):
    path = OUT / name
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def manifest_ids():
    result = {}
    with (DATA/'documents.csv').open() as f:
        for row in csv.DictReader(f):
            result.setdefault(row['split'],[]).append((int(row['position']),int(row['doc'])))
    return {split:np.array([doc for _,doc in sorted(rows)]) for split,rows in result.items()}


def calculate(docs, ids, coeff, labels, groups):
    gid, shared, eligible = (labels[k] for k in ('token_ppmi','shared','eligible'))
    assert np.array_equal(gid >= 0, eligible) and not np.any(shared & eligible)
    positions = len(docs)*64
    assert ids.shape == coeff.shape and ids.shape[:2]==(len(docs),64)
    ids = ids.reshape(positions,-1)
    coeff = coeff.reshape(positions,-1)
    hits = {m:np.empty((positions,groups),bool) for m in DEFINITIONS}
    need80 = np.zeros(positions,np.uint8)
    eligible_any = np.zeros(positions,bool)
    shared_per_position = np.empty(positions,np.float32)
    common_count = total_count = common_hits = 0
    common_energy = total_energy = eligible_energy = 0.
    feature_counts = np.zeros(len(gid),np.int64)
    for start in range(0,positions,8192):
        here = slice(start,min(positions,start+8192))
        j,v = ids[here], coeff[here]
        assert np.all((j>=0)&(j<len(gid))) and np.isfinite(v).all()
        positive = v > 0
        sq = np.square(v, dtype=np.float64)
        sq[~positive] = 0.
        common = positive & shared[j]
        common_e = np.sum(sq*common,axis=1)
        all_e = sq.sum(axis=1)
        np.divide(common_e,all_e,out=shared_per_position[here],where=all_e>0)
        shared_per_position[here][all_e==0] = 0.
        common_energy += common_e.sum()
        total_energy += all_e.sum()
        common_count += int(common.sum())
        total_count += int(positive.sum())
        common_hits += int(common.any(axis=1).sum())
        feature_counts += np.bincount(j[positive],minlength=len(gid))
        local = gid[j]
        eligible_hit = positive & eligible[j]
        rows = np.broadcast_to(np.arange(len(j))[:,None],j.shape)[eligible_hit]
        entries = rows*groups+local[eligible_hit]
        e = np.bincount(entries,weights=sq[eligible_hit],minlength=len(j)*groups).reshape(-1,groups)
        denom = np.sum(sq*eligible_hit,axis=1)
        np.testing.assert_allclose(e.sum(axis=1),denom,rtol=2e-14,atol=1e-15)
        eligible_energy += denom.sum()
        active = denom>0
        eligible_any[here]=active
        hits['or'][here] = np.bincount(entries,minlength=len(j)*groups).reshape(-1,groups)>0
        hits['energy10'][here] = active[:,None] & (e>=.10*denom[:,None])
        top=hits['top1'][here]
        top[:]=False
        indexes=np.flatnonzero(active)
        top[indexes,e[indexes].argmax(axis=1)]=True
        cum = np.sort(e[active],axis=1)[:,::-1].cumsum(axis=1)
        needed=(cum<.80*denom[active,None]).sum(axis=1)+1
        assert np.all(needed<=groups)
        need80[here][active]=needed
    assert total_count==int(feature_counts.sum())
    assert np.array_equal(hits['top1'].sum(axis=1),eligible_any)
    assert not np.any(hits['energy10'] & ~hits['or'])
    common = dict(tokens=positions,total_activation_events=total_count,common_activation_events=common_count,
                  common_event_share=common_count/total_count,common_hit_rate=common_hits/positions,
                  total_energy=total_energy,common_energy=common_energy,eligible_energy=eligible_energy,
                  common_pooled_energy_share=common_energy/total_energy,
                  common_mean_token_energy_share=float(shared_per_position.mean(dtype=np.float64)),
                  no_eligible_energy_tokens=int((~eligible_any).sum()))
    return hits, need80, eligible_any, shared_per_position, common, feature_counts


def summarize(m,k,samples,labels):
    gid=labels['token_ppmi']
    build,fresh=samples
    freq_rows, fits, cluster_stats = [],[],[]
    ratios={}
    for i in range(k):
        members = gid==i
        n = int(members.sum())
        ratio = {}
        for split, item in zip(('build','fresh'),samples):
            frequencies=item['feature_counts'][members] / item['common']['tokens']
            p10,p90 = np.quantile(frequencies,[.1,.9])
            ratio[split]=p90/p10 if p10>0 else np.inf
            cluster_stats.append(dict(model=m,group_count=k,group_id=i,split=split,
                members=n,p10_feature_rate=p10,p90_feature_rate=p90,within_p90_p10=ratio[split]))
        ratios[i]=ratio['fresh']
    for definition in DEFINITIONS:
        b=build['hits'][definition]
        f=fresh['hits'][definition]
        bcount=b.sum(axis=0)
        fcount=f.sum(axis=0)
        order=np.lexsort((np.arange(k),-bcount))
        bcount=bcount[order]
        fcount=fcount[order]
        rate=fcount/len(f)
        fitted,par=predictions(bcount,len(b))
        doc_rate=f.reshape(-1,64,k).mean(axis=1)[:,order]
        z=loss(doc_rate,fitted['zipf']).mean(axis=1)
        e=loss(doc_rate,fitted['exponential']).mean(axis=1)
        gap=z-e
        half_ci=1.96*gap.std(ddof=1)/np.sqrt(len(gap))
        put=dict(model=m,group_count=k,definition=definition)
        fits.append(dict(**put,build_tokens=len(b),heldout_tokens=len(f),heldout_docs=len(gap),
             zipf_alpha=par['zipf_decay'],zipf_amplitude=par['zipf_amplitude'],
             exponential_decay=par['exponential_decay'],exponential_amplitude=par['exponential_amplitude'],
             zipf_nll=z.mean(),exp_nll=e.mean(),delta_nll=gap.mean(),
             delta_low=gap.mean()-half_ci,delta_high=gap.mean()+half_ci,
             preferred='Exponential' if gap.mean()>0 else 'Zipf' if gap.mean()<0 else 'Tie',
             min_rate=rate.min(),max_rate=rate.max(),max_min_ratio=rate.max()/rate.min() if rate.min()>0 else np.inf,
             within_cluster_p90_p10_median=float(np.median(list(ratios.values())))))
        for ix, group in enumerate(order):
            freq_rows.append(dict(**put, build_rank=ix+1,group_id=group,build_hits=bcount[ix],
                heldout_hits=fcount[ix],build_rate=bcount[ix]/len(b),heldout_rate=rate[ix],
                zipf_probability=fitted['zipf'][ix],exponential_probability=fitted['exponential'][ix]))
    return freq_rows,fits,cluster_stats


def main():
    (OUT / ".working").mkdir(exist_ok=True)
    documents=manifest_ids()
    all_freq,all_fits,all_within,all_common=[],[],[],[]
    for m in ARMS:
        keys={k:dict(np.load(DATA/f'routing/groups{k}/{m}_labels.npz')) for k in GROUPS}
        payload={k:[] for k in GROUPS}
        for split in ('build','fresh'):
            with np.load(DATA/f'{m}_{split}.npz') as f:
                docs,ids,v=(f[k] for k in ('docs','j','v'))
            assert np.array_equal(docs,documents[split]) and len(docs)==16384
            for k in GROUPS:
                label=keys[k]
                assert np.array_equal(docs,label['holdout_docs' if split=='fresh' else 'discovery_docs'])
                h,min80,eligible,common_shares,c,count=calculate(docs,ids,v,label,k)
                if split=='build':
                    np.testing.assert_array_equal(count,label['event_counts'])
                payload[k].append(dict(hits=h,common=c,feature_counts=count))
                all_common.append(dict(model=m,group_count=k,split=split,**c))
                if split=='fresh':
                    order=np.lexsort((np.arange(k),-payload[k][0]['hits']['energy10'].sum(axis=0)))
                    freq_rank=np.empty(k,int)
                    freq_rank[order]=np.arange(1,k+1)
                    tmp=OUT/'.working'/f'{m}_groups{k}_tmp.npz'
                    np.savez(tmp,docs=docs,energy_hit=h['energy10'],or_hit=h['or'],min80=min80,
                             eligible_nonempty=eligible,frequency_rank=freq_rank,
                             common_token_energy_share=common_shares)
                    tmp.replace(OUT/'.working'/f'{m}_groups{k}_fresh.npz')
                print(m,k,split,'common',format(c['common_event_share'],'.4%'),
                      format(c['common_pooled_energy_share'],'.4%'),flush=True)
        for k in GROUPS:
            freq,fits,within=summarize(m,k,payload[k],keys[k])
            with (DATA/f'frequency/groups{k}/{m}_rank_frequency.csv').open() as f:
                prior={int(row['group']):row for row in csv.DictReader(f) if row['method']=='token_ppmi'}
            assert all(int(prior[row['group_id']]['heldout_hits'])==row['heldout_hits']
                   and int(prior[row['group_id']]['build_rank'])==row['build_rank']
                   for row in freq if row['definition']=='or')
            all_freq+=freq; all_fits+=fits; all_within+=within
    write('04_frequency_by_cluster.csv',all_freq)
    write('04_frequency_fit.csv',all_fits)
    write('04_within_cluster_frequency.csv',all_within)
    write('04_common_reference.csv',all_common)


if __name__=='__main__':
    main()
