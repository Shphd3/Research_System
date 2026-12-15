"""Treat four query owners and the code-swap closure as linked observations."""
import csv
import argparse
from functools import lru_cache
import numpy as np
from qwen_common import OUT,ARMS,SEEDS,STEPS


NAMES=('course',*ARMS)
CONTRASTS=(('oracle','shared'),('oracle','readout'),('oracle','random_oracle'),
           ('gate','shared'),('gate','random_gate'),('gate','oracle'))


def table(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def normalized_draws(weights):
    return weights/weights.sum(1,keepdims=True)


@lru_cache(maxsize=8)
def bootstrap_weights(n_closure_by_family):
    rng=np.random.default_rng(12031203);reps=1000
    ss=rng.integers(0,3,(reps,3));se=normalized_draws(np.eye(3)[ss].sum(1))
    ff=rng.integers(0,4,(reps,4));offsets=np.r_[0,np.cumsum(n_closure_by_family)];block=np.zeros((reps,offsets[-1]))
    for family,n in enumerate(n_closure_by_family):
        for item in range(4):
            keep=np.flatnonzero(ff[:,item]==family)
            draw=rng.integers(0,n,(len(keep),n));dd=np.zeros((len(keep),n))
            np.add.at(dd,(np.arange(len(keep))[:,None],draw),1.)
            block[np.ix_(keep,np.arange(offsets[family],offsets[family+1]))]+=dd/(4*n)
    w=(block[:,None,:]*se[:,:,None]).reshape(reps,-1)
    assert np.allclose(w.sum(1),1.)
    return w.astype(np.float32)


def confirmation_arrays(step,d,transfer=False):
    rows=[];reference=None
    for seed in SEEDS:
        if transfer:
            path=OUT/'balanced_transfer'/f'seed_{seed}';orig=path/f'orig_{d}_{step:03}.npz';edit=path/f'key_edit_{d}_{step:03}.npz'
        else:
            path=OUT/f'confirm_{seed}'/f'step_{step:03}';orig=path/f'test_d{d}_orig.npz';edit=path/f'test_d{d}_key_edit.npz'
        with np.load(orig) as a,np.load(edit) as b:
            metadata=np.stack([a[k] for k in ('row_id','world_id','closure_id','query_actor','family_id','frequency')])
            if reference is not None and not np.array_equal(reference,metadata):raise ValueError('Seed pairing changed')
            reference=metadata
            if not np.array_equal(a['row_id'],b['row_id']):raise ValueError('Two scored versions differ in row order')
            rows.append(dict(left=np.stack([a[n+'__pred4'] for n in NAMES]),
                             right=np.stack([b[n+'__pred4'] for n in NAMES]),
                             gold=a['answer_ids'],new=b['answer_ids']))
    row,world,closure,owner,family,frequency=reference
    idx=np.lexsort((owner,world)).reshape(-1,4)
    if not np.all(world[idx]==world[idx[:,0],None]):raise ValueError('Broken world grouping')
    if not np.all(owner[idx]==np.arange(4)):raise ValueError('Each visible world must ask all four people')
    for key in ('gold','new'):
        if not np.all(np.diff(np.sort(rows[0][key][idx]),axis=1)>0):raise ValueError('Some world does not have four distinct gold answers')
    u,v=np.stack([r['left'][:,idx] for r in rows]),np.stack([r['right'][:,idx] for r in rows])
    ok=u==rows[0]['gold'][idx];both=ok&(v==rows[0]['new'][idx])
    uniq=1+(np.diff(np.sort(u,axis=-1),axis=-1)!=0).sum(-1)
    return (family[idx[:,0]],frequency[idx[:,0]],closure[idx[:,0]],
            dict(original_fraction=ok.mean(-1),critical_pair_fraction=both.mean(-1),all_four_people_original=ok.all(-1),
                 all_four_people_both_versions=both.all(-1),always_same_code=uniq==1,different_predicted_codes=uniq))


def run(transfer=False):
    output=[];comp=[];dest=OUT/'balanced_transfer' if transfer else OUT
    for step in STEPS:
        for distance in ((0,128,256) if step==600 else (0,)):
            fam,freq,closure,scores=confirmation_arrays(step,distance,transfer)
            for fr in (1,3,8,16):
                nb=[];views=[]
                for f in range(4):
                    selected=(fam==f)&(freq==fr)
                    groups=np.unique(closure[selected]);nb.append(len(groups))
                    members=[np.flatnonzero(selected&(closure==g)) for g in groups]
                    if len({len(x) for x in members})!=1:raise ValueError('Incomplete code-swap closure')
                    ids=np.stack(members)
                    by_closure={metric:param[:,:,ids].mean(-1) for metric,param in scores.items()}
                    views.append(by_closure)
                    for i,seed in enumerate(SEEDS):
                        for a,arm in enumerate(NAMES):
                            output.append(dict(seed=seed,step=step,distance=distance,frequency=fr,family=f,arm=arm,
                                visible_worlds=int(selected.sum()),independent_closures=len(groups),questions=int(4*selected.sum()),
                                **{m:float(s[i,a,selected].mean()) for m,s in scores.items()}))
                w=bootstrap_weights(tuple(nb));mats=[];spec=[]
                for metric in ('critical_pair_fraction','all_four_people_original','all_four_people_both_versions','always_same_code'):
                    x=np.concatenate([z[metric] for z in views],axis=-1)
                    for a,b in CONTRASTS:
                        i,j=NAMES.index(a),NAMES.index(b);mats.append((x[:,i]-x[:,j]).reshape(-1))
                        point=np.mean([z[metric][:,i].mean()-z[metric][:,j].mean() for z in views])
                        spec.append(dict(step=step,distance=distance,frequency=fr,metric=metric,left=a,control=b,
                                         difference=float(point),independent_closures=sum(nb)))
                bounds=np.clip(np.quantile(w@np.asarray(mats,np.float32).T,[.025,.975],axis=0),-1.,1.)
                for j,line in enumerate(spec):comp.append(dict(**line,low95=float(bounds[0,j]),high95=float(bounds[1,j])))
    table(dest/'balanced_world_metrics.csv',output);table(dest/'balanced_closure_paired_ci.csv',comp)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--transfer',action='store_true');run(parser.parse_args().transfer)
