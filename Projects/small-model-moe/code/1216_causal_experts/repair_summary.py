"""Contrast A17 on paired blocks. Draw after collapsing dictionaries, never treat slots as independent."""
import csv
import json
import sys
import shutil
import numpy as np
from util import HERE, ROOT, sha, seal, save
from real_results import dump, verify

DRAWS=2000
RNG=171217


def labels_to_groups(labels):
    idx={}
    for i,name in enumerate(labels):
        if name.startswith(('score_','mse_')):
            mode,seed,policy,k=name.split('_')
            assert int(seed) in (181,182)
            if policy.startswith('random'):policy='random'
            if k=='4':idx.setdefault(mode+'_'+seed+'_'+policy+'_'+k,[]).append(i)
            name=mode+'_'+policy+'_'+k
        idx.setdefault(name,[]).append(i)
    assert len(set(labels))==len(labels)
    for family in ['mse','score']:
        assert len(idx[family+'_random_4'])==16 and len(idx[family+'_effect_4'])==2
    return idx


def evaluate(source):
    manifest=verify(source)
    counts=[];loss=[];tv=[];dom=[];errors=[]
    for block in range(manifest['blocks']):
        with np.load(source/f'b{block:02d}.npz') as r:
            n=len(r['sites'])
            assert (r['sites']//8192==block).all()
            if not block:labels=r['labels'].tolist()
            assert r['labels'].tolist()==labels
            counts.append(n)
            for key,table in [('loss',loss),('tv',tv),('dominant',dom)]:
                assert r[key].shape==(len(labels),n) and np.isfinite(r[key]).all()
                table.append(r[key].sum(-1))
            errors.append(abs(r['loss'][:2]-r['loss'][2:4]).sum(-1))
    cnt=np.asarray(counts)
    total=cnt.sum()
    assert len(cnt)==64 and int(total)==manifest['n']
    assert labels[:4]==['native','swap','a16_native','a16_swap']
    idx=labels_to_groups(labels)
    mean=lambda arr,i:np.asarray(arr)[:,i].mean(1)
    by_key={k:mean(loss,ix) for k,ix in idx.items()}
    wt=np.random.default_rng(RNG).multinomial(64,np.ones(64)/64,size=DRAWS)
    wt=np.concatenate([np.ones((1,64)),wt])
    denom=wt@cnt
    orig=by_key['native']
    gap=wt@(by_key['swap']-orig)
    assert (gap>0).all()
    rows=[]
    ci=lambda x:dict(zip(['estimate','lo','hi'],[float(x[0]),*map(float,np.quantile(x[1:],[.025,.975]))]))
    for k,x in by_key.items():
        rem=wt@(x-orig)
        out=dict(method=k,n=int(total),nll=x.sum()/total,tv=mean(tv,idx[k]).sum()/total,
              same_top=mean(dom,idx[k]).sum()/total,delta=rem[0]/total,**ci(1.-rem/gap))
        rows.append(out)
    scores={e['method']:e for e in rows}
    assert abs(scores['svd_7']['estimate']-1)<1e-4
    pairs=[]
    for mode in ('mse','score'):
        main=mode+'_effect_4'
        for other in [mode+'_random_4',mode+'_magnitude_4','raw_4','pca_4','ortho_4','svd_4',
                      ('mse' if mode=='score' else 'score')+'_effect_4']:
            vals=wt@(by_key[other]-by_key[main])/denom
            pairs.append(dict(method=main,against=other,**ci(vals)))
    comparisons={(a['method'],a['against']):a['lo'] for a in pairs}
    q='mse_effect_4'
    summary=dict(a16_gap=scores['a16_swap']['nll']-scores['a16_native']['nll'],
                 fp32_gap=gap[0]/total,mae=(np.sum(errors,axis=0)/total).tolist(),
                 over_half=bool(scores[q]['lo']>.5),
                 controls=all(comparisons[q,k]>0 for k in ['mse_random_4','raw_4','pca_4','ortho_4']),
                 beats_direct=comparisons[q,'svd_4']>0)
    return rows,pairs,summary


def main():
    summaries={}; results=[]; pairs=[];inputs={}
    for i in (0,1):
        base=ROOT/f'a17_blocks_{i}'
        rows,comparisons,summary=evaluate(base)
        inputs[str(i)]=sha(base/'manifest.json')
        model=['f10.3','f5b.4'][i]
        for g,vals in [(results,rows),(pairs,comparisons)]:g.extend(dict(model=model,**r) for r in vals)
        summaries[model]=summary
        print(model,summary)
        a16=next(r for r in csv.DictReader(open(ROOT/'a16_pilot_summary/stats.csv'))
                     if r['id']==str(i+3) and r['group']=='x_first_tail' and r['metric']=='swap')
        assert abs(float(a16['estimate'])-summary['a16_gap'])<1.e-5
    dest=ROOT/'a17_summary'
    dest.mkdir()
    shutil.copy(__file__,dest)
    dump(dest/'summary.csv',results)
    dump(dest/'comparisons.csv',pairs)
    save(dest/'verdict.json',summaries)
    seal(dest,dict(inputs=inputs,draws=DRAWS,seed=RNG,unit='paired 32-document blocks',verdict=summaries))


if __name__=='__main__':main()

