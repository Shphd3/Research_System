"""Hierarchical clustering of held-out official-SAE deltas, with lexical and template controls."""
import argparse
import collections
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree
from sklearn.preprocessing import normalize
from c_common import ROOT, SEEDS, atomic, hist
B=ROOT/'B'
C=ROOT/'C'/'natural'


def tokens(t):
    return set(re.findall(r"[a-z]+|\d+",t.lower()))


def jacc(a,b):
    return len(a&b)/max(1,len(a|b))


def row_group(r):
    return r['corpus']+'::'+r['family']


def op(r):
    if r.get('variant') in ('irrelevant','irrelevant_ctrl','ctrl'):
        return 'irrelevant_edit'
    return r['operation']


def concept(r):
    # Only behavioural effect of the edited condition has shared annotation across weather and natural tests.
    if r.get('variant')=='step_edge':return r['operation']
    return 'preserves_target' if r['gold_orig']==r['gold_edited'] else 'changes_target'


def domain(r):
    return r.get('domain',r['corpus'])


def grouped_boot(d, groups,seed):
    unique=list(dict.fromkeys(groups))
    if not unique:return {'n':0}
    g=np.array(groups);d=np.array(d)
    means=[d[g==name].mean() for name in unique]
    rng=np.random.default_rng(seed)
    draws=np.array(means)[rng.integers(len(means),size=(1000,len(means)))].mean(1)
    return dict(n=len(d),families=len(means),mean=float(np.mean(means)),lo=float(np.quantile(draws,.025)),hi=float(np.quantile(draws,.975)))


def evaluate(rows,ids,routes,seed,across,refs):
    docs={i:tokens(rows[i]['orig']) for i in set(ids)|set(refs)}
    pos=[];neg=[];groups=[];triples=[]
    rng=np.random.default_rng(seed+59)
    # Select a matched pair for each anchor independently of feature values. Cluster uncertainty at source family.
    for i in ids:
        r=rows[i]; key=concept(r) if across else op(r)
        eligible=[j for j in refs if rows[j]['case']!=r['case'] and row_group(rows[j])!=row_group(r)
                  and ((domain(rows[j])!=domain(r)) if across else (rows[j]['corpus']==r['corpus']))]
        if not eligible:continue
        keyfn=concept if across else op
        p=[j for j in eligible if keyfn(rows[j])==key]; n=[j for j in eligible if keyfn(rows[j])!=key]
        if not p or not n:continue
        # Nearest lexical rival matched on lexical overlap to the same-operation comparator.
        f=int(rng.choice(p))
        sim=jacc(docs[i],docs[f])
        rivals=sorted(n,key=lambda j:(abs(jacc(docs[i],docs[j])-sim),-jacc(docs[i],docs[j]),j))
        k=rivals[0]
        pos.append(routes[i]==routes[f]);neg.append(routes[i]==routes[k]);groups.append(row_group(r))
        triples.append(dict(anchor=r['id'],anchor_family=row_group(r),anchor_corpus=r['corpus'],operation=key,positive=rows[f]['id'],negative=rows[k]['id'],
                            positive_similarity=sim,negative_similarity=jacc(docs[i],docs[k]),
                            same_cluster_positive=bool(pos[-1]),same_cluster_negative=bool(neg[-1])))
    result=grouped_boot(np.array(pos,dtype=float)-np.array(neg,dtype=float),groups,seed)
    if pos:result.update(same=float(np.mean(pos)),different=float(np.mean(neg)))
    return result,triples


def heldout(rows,seed):
    rng=np.random.default_rng(seed)
    fit=[];test=[]
    for corpus in sorted({r['corpus'] for r in rows}):
        grp=sorted({row_group(r) for r in rows if r['corpus']==corpus})
        if len(grp)<2:
            test+= [i for i,r in enumerate(rows) if r['corpus']==corpus]
            continue
        rng.shuffle(grp); n=max(1,round(len(grp)*.5))
        train=set(grp[:n])
        for i,r in enumerate(rows):
            if r['corpus']==corpus:(fit if row_group(r) in train else test).append(i)
    return np.array(fit),np.array(test)


def run(kind):
    dest=C if kind=='edits' else C/'step_edges'
    dest.mkdir(parents=True,exist_ok=True)
    partitions=['weather','natural'] if kind=='edits' else ['step_edges']
    rows=[]
    for name in partitions:
        rows.extend(json.loads(x) for x in (B/(name+'_metadata.jsonl')).open())
    for r in rows:
        r.setdefault('case',r['id'].split('::')[0])
    all_ids=np.array([r['id'] for r in rows])
    counts=collections.Counter(r['corpus'] for r in rows)
    results=[];examples=[];triples=[];assign=[]
    for layer in (12,15):
        values=[];names=[]
        for name in partitions:
            prefix=name+('_delta' if name!='step_edges' else '')
            with np.load(B/(prefix+f'_L{layer}.npz')) as data:
                names.extend(data['ids'].astype(str));values.append(data['delta'].astype(np.float32))
        assert np.array_equal(names,all_ids)
        x=np.concatenate(values)

        for s in SEEDS:
            fit,test=heldout(rows,s)
            if len(fit)<4 or not len(test):continue
            keep=np.any(x[fit]!=0,axis=0)
            if not keep.any():continue
            vals=normalize(x[:,keep])
            # Average-linkage of unit vectors. Euclidean distances here are monotone in cosine similarity.
            local=cut_tree(linkage(vals[fit],method='average',metric='euclidean'),n_clusters=4)[:,0]
            centers=normalize(np.stack([vals[fit[local==k]].mean(0) for k in range(4)]))
            groups=(vals@centers.T).argmax(1);groups[fit]=local
            # Baseline for a coarse answer-flip cluster: a single scalar displacement can partition causal vs placebo edits.
            from sklearn.cluster import KMeans
            magnitude=np.linalg.norm(x,axis=1)[:,None]
            scalar=KMeans(n_clusters=4,random_state=s,n_init=10).fit(magnitude[fit]).predict(magnitude)
            for which,ids in [('discovery',fit),('heldout',test)]:
                results.append(dict(layer=layer,seed=s,subset=which,kind='load',n=len(ids),**hist(groups[ids])))
                for i in ids:assign.append(dict(layer=layer,seed=s,subset=which,id=rows[i]['id'],cluster=int(groups[i])))
            for across in (False,True):
                refs=test if across else fit
                res,trs=evaluate(rows,test,groups,s,across,refs)
                nul,null_trs=evaluate(rows,test,scalar,s,across,refs)
                for t,v in zip(trs,null_trs):
                    if (t['anchor'],t['positive'],t['negative'])!=(v['anchor'],v['positive'],v['negative']):raise ValueError('Unpaired lexical controls')
                    t['norm_positive']=v['same_cluster_positive'];t['norm_negative']=v['same_cluster_negative']
                results.append(dict(layer=layer,seed=s,subset='heldout',kind='cross_corpus' if across else 'within_corpus',**res))
                triples.extend([dict(seed=s,layer=layer,across=across,**t) for t in trs])
            rng=np.random.default_rng(s+212)
            for k in range(4):
                pool=list(test[groups[test]==k]);rng.shuffle(pool)
                chosen=[]
                # Random within source family; seek multiple sources when this cluster supports them.
                for i in pool:
                    if row_group(rows[i]) not in {row_group(rows[j]) for j in chosen}:chosen.append(i)
                    if len(chosen)==3:break
                for i in pool:
                    if len(chosen)>=3:break
                    if i not in chosen:chosen.append(i)
                for i in chosen:examples.append(dict(layer=layer,seed=s,cluster=k,**rows[i]))
    combined=[]
    for layer in (12,15):
        for across in (False,True):
            pool=[r for r in triples if r['layer']==layer and r['across']==across]
            if not pool:continue
            fam=sorted({r['anchor_family'] for r in pool})
            mat=np.full((len(SEEDS),len(fam)),np.nan)
            for i,s in enumerate(SEEDS):
                for j,f in enumerate(fam):
                    obs=[float(r['same_cluster_positive'])-float(r['same_cluster_negative']) for r in pool if r['seed']==s and r['anchor_family']==f]
                    if obs:mat[i,j]=np.mean(obs)
            scalar_mat=np.full_like(mat,np.nan)
            for i,s in enumerate(SEEDS):
                for j,f in enumerate(fam):
                    obs=[float(r['norm_positive'])-float(r['norm_negative']) for r in pool if r['seed']==s and r['anchor_family']==f]
                    if obs:scalar_mat[i,j]=np.mean(obs)
            rng=np.random.default_rng(4371);draws=[];scalar_draws=[];diff_draws=[]
            while len(draws)<1000:
                ss=rng.integers(0,len(SEEDS),len(SEEDS))
                ff=rng.integers(0,len(fam),len(fam))
                cells=mat[ss[:,None],ff[None,:]];base=scalar_mat[ss[:,None],ff[None,:]]
                if np.isfinite(cells).any():
                    draws.append(float(np.nanmean(cells)));scalar_draws.append(float(np.nanmean(base)));diff_draws.append(float(np.nanmean(cells-base)))
            combined.append(dict(layer=layer,across=across,n_distinct_anchors=len({r['anchor'] for r in pool}),n_families=len(fam),paired_gap=float(np.nanmean(mat)),lo=float(np.quantile(draws,.025)),hi=float(np.quantile(draws,.975)),
                    scalar_gap=float(np.nanmean(scalar_mat)),scalar_lo=float(np.quantile(scalar_draws,.025)),scalar_hi=float(np.quantile(scalar_draws,.975)),
                    above_norm=float(np.nanmean(mat-scalar_mat)),above_norm_lo=float(np.quantile(diff_draws,.025)),above_norm_hi=float(np.quantile(diff_draws,.975)),
                    lexical_match_mae=float(np.mean([abs(r['positive_similarity']-r['negative_similarity']) for r in pool]))))
    atomic(dest/'c3_audit.json',dict(counts=dict(counts),cases={k:len({r['case'] for r in rows if r['corpus']==k}) for k in counts},
          settings='train-only active mask and hierarchical clusters, heldout nearest unit centroid, source-family resampling, 1000 draws; descriptive subjects preselected by activation sensitivity',results=results,paired_summary=combined))
    for name,rr in [('examples',examples),('assignments',assign),('triplets',triples)]:
        (dest/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rr))
    print('C3 complete',counts,flush=True)


if __name__=='__main__':
    run('edits');run('steps')
