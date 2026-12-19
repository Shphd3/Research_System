"""One-epoch routing contrast with shared seeds, examples, studies and experts."""
import json
import shutil
import hashlib
import numpy as np
from cross16 import load_scores, WORLDS, boot_counts, paired, DRAWS, SEED
from util import ROOT, HERE, sha, seal
from real_results import dump


def check(stages):
    rows=[]
    assert len(stages['s64'])==7
    for w in WORLDS:
        d=ROOT/f'corpus_alias_nested{w}'
        data=np.load(d/'train.npy',mmap_mode='r')
        idx=np.random.default_rng(702000+w).permutation(len(data))
        stream=hashlib.sha256(data[idx].tobytes()).hexdigest()
        init={}
        for t in ('s58','s64'):
            for i,key in enumerate(stages[t]):
                b=ROOT/f'{t}_nested{w}'/f's{w+2000}_{key}'
                m=json.load(open(b/'metrics.json'))
                c=json.load(open(b/'config.json'))
                assert m['model']['arm']==key and m['seed']==2000+w
                assert c['data_seed']==702000+w and c['dataset_sha256']==sha(d/'manifest.json')
                assert m['stream_sha256']==stream and m['budget']==2293760 and c['epochs']==1
                assert m['params']==(711735 if t=='s64' else 547895)
                assert c.get('skip_epochs',0)==0
                for field in (['trunk_sha256'] if t=='s58' else
                              ['trunk_sha256','expert_sha256','router_start_sha256','head_sha256']):
                    assert init.setdefault(field,m[field])==m[field],(w,key,field)
        rows.append(dict(world=w,stream=stream,**init))
    for field in ['stream','trunk_sha256','expert_sha256','router_start_sha256','head_sha256']:
        assert len({r[field] for r in rows})==len(WORLDS)
    return rows


def run():
    scores={}; arms={}; ids={}
    for tag in ('s64','s58'):
        scores[tag],arms[tag],ids[tag]=load_scores(tag)
    hashes=check(arms)
    a=scores['s64']
    weights=boot_counts()
    pairs=[]; criteria=[]
    for t,j in [('s64',j) for j in range(1,7)]+[('s58',0)]:
        b=scores[t]
        comp={}
        for (i,k),l in a.items():
            if i or (j,k) not in b:continue
            r=b[j,k]
            comp[k]=dict(tag=t,id=j,metric=k,left=l.mean(),right=r.mean(),**paired(l-r,weights))
            pairs.append(comp[k])
        passed=(comp['specific']['wins'] and
                all(comp[k]['lo']>=-.01 for k in ('regular','shared','head_specific')))
        criteria.append(dict(tag=t,id=j,win=int(passed),delta=comp['specific']['delta'],
                 lower=comp['specific']['lo'],upper=comp['specific']['hi'],positive=comp['specific']['positive'],
                 stable=int(a[0,'pass_nested_switch'].sum())))
    dest=ROOT/'s64_confirm16'
    dest.mkdir()
    for fname in ('cross16.py','s64_compare.py'):shutil.copy(HERE/fname,dest)
    dump(dest/'pairs.csv',pairs)
    dump(dest/'hashes.csv',hashes)
    dump(dest/'criteria.csv',criteria)
    primary=all(x['win']==1 for x in criteria[:5])
    seal(dest,dict(inputs=ids,draws=DRAWS,seed=SEED,worlds=list(WORLDS),primary=primary))
    print('primary',primary,'stable',criteria[0]['stable'],'wins', [r['win'] for r in criteria])


if __name__=='__main__':run()
