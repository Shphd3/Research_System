"""Post-hoc checks on saved data only. Refitting the paired bases diagnoses sampling sensitivity."""
import csv,sys,json
from collections import defaultdict
import numpy as np
from analyze import partition,bootmatrix,P,REL,table,read
from panel import OLD,OUT,dump,sha
from pathlib import Path

def resample_reference(data,seed,B):
    rng=np.random.default_rng(seed); draw=np.zeros((B+1,len(data)))
    for rel in REL:
        keys=sorted(set(x['group'] for x in data if x['stratum']==rel))
        ids=np.array([[x['group']==key for x in data] for key in keys])
        counts=rng.multinomial(len(keys),np.ones(len(keys))/len(keys),size=B)
        draw[1:]+=counts@ids
    draw[0]=1
    return draw

def calc(C,CT,target2,operator,counts):
    active=np.where(counts>0)[0]
    if len(active)<8:return np.nan
    d=np.sqrt(counts[active])
    W=C[np.ix_(active,active)]*d[None,:]*d[:,None]
    lam,U=np.linalg.eigh(W)
    if lam[-8]<lam[-1]*1e-8:return np.nan
    S=(U[:,-8:]/np.sqrt(lam[-8:])).T@(d[:,None]*(CT[active]@operator.T))
    return float(np.sum(S**2,axis=0)@P/target2)

def run(which):
    root=OUT/'run1'/which;analysis=OUT/'results'/which;dest=OUT/'audit'/which
    rows=read(root/'rows.jsonl');dest.mkdir(parents=True,exist_ok=False)
    matched=defaultdict(list)
    with (analysis/'paired.csv').open() as f:
        for r in csv.DictReader(f):matched[r['kind'],r['fact']].append(r['both']=='True')
    I=partition(rows,'qa','common_fit');J=partition(rows,'copy','common_fit')
    target=partition(rows,'qa','tail_eval')
    B=500;W=bootmatrix([rows[i] for i in target])[:B+1]
    # sample from stored document blocks, preserving both prompt orders
    assert (np.isclose(W.sum(axis=2),1)).all()
    c=resample_reference([rows[i] for i in I],997,B)
    same=np.array([rows[i]['query']==rows[j]['query'] for i,j in zip(I,J)])
    ok_copy=np.array([all(matched['copy',rows[i]['fact']]) for i in I])
    ok_both=np.array([all(matched['qa',rows[i]['fact']]) for i in I])&ok_copy
    variants={'same_position':same,'copy_pass':ok_copy,'both_pass':ok_both}
    results=[];rob=[];samples={}
    for layer in json.loads((root/'setup.json').read_text())['spec']['layers']:
        data=dict(np.load(root/f'L{layer}/grams.npz'))
        with (analysis/f'L{layer}/overlap.csv').open() as f:
            table0={(x['block'],x['reference']):float(x['kappa']) for x in csv.DictReader(f) if int(x['rank'])==8}
        for block in ('Q','K','V','QKV'):
            G=sum(data[b] for b in block)
            t=G[np.ix_(target,target)]
            denom=np.einsum('bri,ij,brj->br',W,t,W,optimize=True)@P
            cols=[];more=[]
            for label,ids in [('hot_qa',I),('hot_copy',J)]:
                C=G[np.ix_(ids,ids)]; CT=G[np.ix_(ids,target)]
                z=np.array([calc(C,CT,d,m,n) for d,m,n in zip(denom,W,c)])
                assert abs(z[0]-table0[block,label])<1e-7
                assert np.isfinite(z).all()
                cols.append(z)
                for name,sel in variants.items():
                    y=calc(C,CT,denom[0],W[0],sel.astype(float))
                    rob.append(dict(layer=layer,block=block,reference=label,filter=name,
                         n_ref=int(sel.sum()),pairs=len(set(rows[i]['group'] for i in ids[sel])),
                         rank8=y if np.isfinite(y) else ''))
                samples[f'L{layer}_{block}_{label}']=z
            diff=cols[0]-cols[1]
            l,h=np.quantile(diff[1:],[.025,.975])
            results.append(dict(layer=layer,block=block,qa=cols[0][0],copy=cols[1][0],diff=diff[0],
                                p025=l,p975=h,positive_trials=int((diff[1:]>0).sum()),n_boot=B))
            print(which,layer,block,np.round([diff[0],l,h],4),flush=True)
    table(dest/'refit.csv',results);table(dest/'matched.csv',rob)
    np.savez_compressed(dest/'bootstrap.npz',**samples)
    dump(dest/'provenance.json',dict(program=sha(Path(__file__)),parent=sha(analysis/'analysis.json'),
           seed_fit=997,seed_eval=1214,replicates=B,kind='stratified paired document bootstrap, refit both reference bases'))
if __name__=='__main__':run(sys.argv[1])
