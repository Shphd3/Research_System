"""Fit and rebuild frozen single-member spectral groups on separate documents."""
import argparse
import csv
import json
import sys

import numpy as np
from scipy import sparse

from cluster_config import GROUPS, N_FEATURES, N_POS, PANEL, PRIOR, RUN
sys.path.insert(0, str(PRIOR))
from group_fit import (attach_tokens, cluster, column_sum, doc_rows, feature_cohorts,
                       group_graph, spectral_embedding)
from group_score import aligned_agreement, buckets, shuffle


def roster():
    with (PANEL/'documents.csv').open() as f:
        raw = list(csv.DictReader(f))
    return {split: np.array([int(r['doc']) for r in sorted(
        (r for r in raw if r['split']==split),key=lambda r:int(r['position']))])
        for split in ('build','replicate','fresh')}


def read(split, expected):
    with np.load(RUN/f'qwen35_{split}.npz') as f:
        docs, ids, coeff = f['docs'],f['j'],f['v']
    assert np.array_equal(docs,expected)
    assert ids.shape==coeff.shape==(len(expected),N_POS,50)
    assert np.isfinite(coeff).all() and ids.min()>=0 and ids.max()<N_FEATURES
    keep=coeff.reshape(-1,50)!=0
    features=ids.reshape(keep.shape)[keep]
    occupied=np.r_[0,np.cumsum(keep.sum(1))]
    events=sparse.csr_matrix((np.ones(len(features),np.float32),features,occupied),
                             shape=(len(keep),N_FEATURES))
    events.sum_duplicates()
    assert events.nnz==len(features)
    energy=np.bincount(features,weights=np.square(coeff.reshape(keep.shape)[keep],dtype=np.float64),
                       minlength=N_FEATURES)
    return events,energy


def stages(events, energy, n_docs):
    docs=doc_rows(n_docs,N_POS)@events
    docs.data.fill(1.)
    core, tail, shared, eligible, count, doc_count=feature_cohorts(events,docs)
    keep=core[np.argsort(count[core],kind='stable')[-12000:]]
    print('support',n_docs,'common',shared.sum(),'eligible',eligible.sum(),'anchors',len(keep),flush=True)
    graph=group_graph(events[:,keep])
    meta=dict(core=core, shared=shared, eligible=eligible, tail=tail, event_counts=count,
              doc_counts=doc_count, feature_energy=energy)
    for k in GROUPS:
        idx,vec=spectral_embedding(graph,k)
        anchors=np.full(N_FEATURES,-1,np.int16)
        anchors[keep[idx]]=cluster(vec,k)
        labels=attach_tokens(events,anchors,eligible,k)
        assert set(np.unique(labels[labels>=0]))==set(range(k))
        yield k, dict(token_ppmi=labels,core__token_ppmi=anchors,n_groups=k,**meta)


def commit(k, split, raw, docs):
    output=RUN/'routing'/f'groups{k}'
    output.mkdir(parents=True,exist_ok=True)
    suffix='labels' if split=='build' else 'replicate'
    tmp=output/f'qwen35_{suffix}.tmp.npz'
    np.savez_compressed(tmp,**raw,discovery_docs=docs['build'],replicate_docs=docs['replicate'],
                        holdout_docs=docs['fresh'],tail_refit=raw['tail'],tail_frozen=raw['tail'])
    tmp.replace(output/f'qwen35_{suffix}.npz')
    print(split,k,'groups available; assigned',int(np.sum(raw['token_ppmi']>=0)),flush=True)


def compare():
    rows=[]
    rng=np.random.default_rng(5083)
    for k in GROUPS:
        output=RUN/'routing'/f'groups{k}'
        with np.load(output/'qwen35_labels.npz') as a,np.load(output/'qwen35_replicate.npz') as b:
            x,y=(d['core__token_ppmi'] for d in (a,b))
            take=np.flatnonzero((x>=0)&(y>=0))
            assert len(take)>k
            agreement, matrix=aligned_agreement(x[take],y[take],k)
            strata=buckets(take,a['event_counts'],a['feature_energy'])
            random=np.array([aligned_agreement(x[take],shuffle(y,strata,rng)[take],k)[0] for _ in range(24)])
            rows.append(dict(groups=k,both_anchor_features=len(take),same_group=int(round(agreement*len(take))),
                             agreement=agreement,matched_random_mean=random.mean(),
                             matched_random_lo=np.percentile(random,2.5),matched_random_hi=np.percentile(random,97.5)))
            np.savez_compressed(output/'stability_raw.npz',feature_ids=take,contingency=matrix,random=random)
    with (RUN/'cluster_stability.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(rows,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--split',choices=('build','replicate','both','compare'),default='both')
    split=cli.parse_args().split
    docs=roster()
    passes=('build','replicate') if split=='both' else () if split=='compare' else (split,)
    for key in passes:
        x,e=read(key,docs[key])
        for k,data in stages(x,e,len(docs[key])):
            commit(k,key,data,docs)
        del x,e
    if split in ('both','compare'):
        compare()
