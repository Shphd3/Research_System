"""Bounds on predictability from row/column summaries, without group or old-policy labels."""
from functools import lru_cache
from itertools import combinations,permutations
import argparse
import shutil

import pandas as pd
from sources import *


BLOCKS = np.asarray(list(combinations(range(16),4)))


def summaries(obs):
    """Discard all 192 observed input/output pairings after sufficient summaries."""
    absent = np.stack([np.setdiff1d(np.arange(16),v) for v in obs])
    counts = np.stack([np.bincount(y[y>=0],minlength=16) for y in obs.T])
    missing = obs<0
    assert absent.shape==(16,4)
    assert (missing.sum(1)==4).all() and (missing.sum(0)==4).all()
    assert (counts.sum(1)==12).all() and (counts.sum(0)==12).all()
    return absent,counts,missing


def partitions(counts):
    # If a block applies to k latent parents, the column has exactly 3k
    # examples from it. Its count for each symbol can be at most k.
    part = counts[:,BLOCKS]
    total = part.sum(2)
    valid = ((total%3==0)&(part.max(2)<=total//3)).all(0)
    items = [set(a) for a in BLOCKS[valid]]
    def recurse(left,current):
        if not left:
            yield np.stack([sorted(b) for b in current])
            return
        first = min(left)
        for block in items:
            if first in block and block<=left:
                yield from recurse(left-block,current+[block])
    return list(recurse(set(range(16)),[]))


@lru_cache(maxsize=4096)
def choices(values):
    return np.array(sorted(set(permutations(values))))


def enumerate_rows(pool,rows,cols,remaining,allow):
    # Each column has only four outstanding labels. Assess both the column
    # alone and the consistency constraint across the four missing columns.
    by_col = {}
    for x in cols:
        labels = np.repeat(np.arange(16),remaining[x])
        assert len(labels)==4
        orderings = choices(tuple(labels))
        candidates = orderings[allow[rows,orderings].all(-1)]
        if not len(candidates): return False
        by_col[x] = candidates
    ix = sorted(cols,key=lambda c:len(by_col[c]))
    used = np.zeros((len(rows),16),bool)
    any_ok = False
    def descend(k,steady):
        nonlocal any_ok
        if k==4:
            for x,labels in steady:
                pool[rows,x,labels]=True
            any_ok = True
            return
        x = ix[k]
        for labels in by_col[x]:
            if used[np.arange(4),labels].any():continue
            used[np.arange(4),labels]=True
            descend(k+1,steady+[(x,labels)])
            used[np.arange(4),labels]=False
    descend(0,[])
    return any_ok


def solve(absent,counts,missing):
    # No observed y[x,name], no old policy, no known partition, no grouping
    # label. Inputs are just 16 missing-output sets, counts, and holes.
    permit = np.zeros((16,16),bool)
    permit[np.arange(16)[:,None],absent] = True
    row = permit[:,None,:]&missing[:,:,None]
    scores = {}
    scores['row'] = row
    for key,v in [('rare',-counts),('frequent',counts)]:
        bound = np.where(row,v[None],-999)
        scores[key] = row&(bound==bound.max(2,keepdims=True))
    masks,group = np.unique(missing,axis=0,return_inverse=True)
    assert masks.shape==(4,16)
    colourings = partitions(counts)
    assert len(colourings)
    n_valid = n_ok = 0
    col = np.zeros_like(row)
    inter = np.zeros_like(row)
    support = np.zeros_like(row)
    for blocks in colourings:
        latent = np.empty(16,int)
        latent[blocks]=np.arange(4)[:,None]
        # A row is missing one value per semantic block. No old parent is needed.
        remaining = counts[:,blocks].sum(2)[:,latent]//3-counts
        assert remaining.min()>=0 and (remaining.sum(1)==4).all()
        potential = (remaining[None]>0)&missing[:,:,None]
        col |= potential
        inter |= row&potential
        if not (np.sort(latent[absent],axis=1)==np.arange(4)).all():continue
        n_valid+=1
        trial = np.zeros_like(row)
        consistent = all(enumerate_rows(trial,np.flatnonzero(group==k),np.flatnonzero(mask),
                                       remaining,permit) for k,mask in enumerate(masks))
        if consistent:
            support |= trial
            n_ok+=1
    scores.update(column=col,row_column=inter,complete=support)
    assert n_ok>0 and (support.any(2)==missing).all()
    return scores,dict(partitions=len(colourings),row_valid=n_valid,feasible=n_ok)


def report(tag,name):
    folder = ROOT/'analysis'/name
    folder.mkdir(parents=True)
    src = ROOT/'certificates'/tag
    permit = read(src/'manifest.json')
    check_files(src,permit['files'])
    strict(['um1217_inputs_'+tag],folder/'access.json')
    data = verify('inputs/'+tag)
    assert sha(ROOT/'inputs'/tag/'manifest.json')==permit['data_hash']
    records = []
    for r in data['records']:
        w = r['w']
        for cell in ['c0n0','c0n1','c1n0','c1n1']:
            case = src/f'w{w}_{cell}.npz'
            with np.load(case) as q:
                visible = q['visible']
                inputs = summaries(visible)
                pools,summary = solve(*inputs)
                # Only the audit accesses the hidden labels and role flags.
                actual = q['actual']
                names = q['name']
            with np.load(ROOT/'inputs'/tag/f'w{w}.npz') as v:
                order = np.argsort(v['names'])[names]
                modified = v['role_'+cell][order].astype(bool)
                assert np.array_equal(v[cell][order],actual)
            blank = inputs[2]
            packed = {}
            for key,pool in pools.items():
                n = pool.sum(2)
                right = np.take_along_axis(pool,actual[:,:,None],axis=2)[:,:,0]
                assert (n[blank]>0).all()
                if key not in ('rare','frequent'):
                    assert right[blank].all()
                packed[key]=np.packbits(pool,axis=2)
                for subset,ix in [('all',blank),('modified',blank&modified),('pass',blank&~modified)]:
                    records.append(dict(w=w,cell=cell,heuristic=key,subset=subset,**summary,
                                        n=int(ix.sum()),correct_unique=int(((n==1)&ix&right).sum()),
                                        possible_mean=float(n[ix].mean()),
                                        tie_acc=float((right[ix]/n[ix]).mean()),
                                        log_size=float(np.log(n[ix]).mean())))
            np.savez(folder/case.name,**packed)
            print(w,cell,summary,records[-3]['correct_unique'],flush=True)
    table=pd.DataFrame(records)
    table.to_csv(folder/'cases.csv',index=False)
    table.groupby(['cell','heuristic','subset']).mean(numeric_only=True).to_csv(folder/'means.csv')
    shutil.copyfile(HERE/'ss_shortcuts.py',folder/'ss_shortcuts.py')
    seal(folder,dict(certificate=sha(src/'manifest.json'),dataset=tag,
                     score='Expected exact accuracy of uniform selection from the feasible set.'))


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('tag')
    a.add_argument('output')
    args = a.parse_args()
    report(args.tag,args.output)

