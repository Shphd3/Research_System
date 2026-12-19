"""Exhaustive certificate from demonstrations. The true latent grouping is never an input."""
import argparse
from itertools import product

from ss_tasks import *


def colourings(omitted):
    """Enumerate every four-colouring up to a common renaming of the four groups."""
    conflict = [set() for _ in range(16)]
    for row in omitted:
        for a in row:
            conflict[a].update(set(row)-{a})
    colour = np.full(16,-1,int)
    colour[omitted[0]] = np.arange(4)
    size = [1]*4

    def recur():
        if min(colour)>=0:
            yield colour.copy()
            return
        # Most constrained label first. Every legal option is enumerated.
        left = [i for i in range(16) if colour[i]<0]
        avail = {i:set(k for k in range(4) if size[k]<4)-{colour[j] for j in conflict[i]} for i in left}
        u = min(left,key=lambda i:(len(avail[i]),-len(conflict[i])))
        for b in sorted(avail[u]):
            colour[u] = b
            size[b] += 1
            yield from recur()
            colour[u] = -1
            size[b] -= 1
    yield from recur()


def solve(obs):
    """obs contains 12 observed outputs per row and -1 for unobserved entries.

    Any feasible latent assignment must include one row for each omission
    pattern within any family, with the same output block at each x. We
    intentionally keep a SUPERSET of assignments by accepting every such
    local family independently. If even this superset is unanimous, all
    assignments consistent with the full generator must agree on the label.
    """
    hidden = obs<0
    holes = np.stack([np.flatnonzero(a) for a in hidden])
    assert holes.shape==(16,4)
    absent = np.stack([np.setdiff1d(np.arange(16),a) for a in obs])
    assert absent.shape==(16,4)
    patterns,ids = np.unique(holes,axis=0,return_inverse=True)
    assert patterns.shape==(4,4) and (np.sort(patterns.ravel())==np.arange(16)).all()
    cliques = np.asarray(list(product(*(np.flatnonzero(ids==g) for g in range(4)))))
    assert cliques.shape==(256,4)
    choices = np.zeros((16,16,16),bool)
    drawn = 0
    good = 0
    subsets = 0
    for colour in colourings(absent):
        drawn+=1
        labels = np.empty((16,4),int)
        labels[np.arange(16)[:,None],colour[absent]]=absent
        observed = np.where(hidden,-1,colour[obs])
        blocks = observed[cliques]
        high = blocks.max(1)
        low = np.where(blocks==-1,4,blocks).min(1)
        # All three visible examples assign x to the same group. Each
        # omitted quadruple must include one distinct label of each group.
        valid = ((high==low).all(1)&(np.sort(high[:,patterns],2)==np.arange(4)).all((1,2)))
        if not valid.any(): continue
        if len(np.unique(cliques[valid]))<16: continue
        good+=1
        subsets+=int(valid.sum())
        for rows,groups in zip(cliques[valid],high[valid]):
            for a in rows:
                x = holes[a]
                choices[a,x,labels[a,groups[x]]] = True
    count = choices.sum(-1)
    unique = (count==1)&hidden
    response = np.where(unique,choices.argmax(-1),-1)
    return response,dict(partitions=drawn,possible=good,families=subsets,
                         unique=int(unique.sum()),total=int(hidden.sum()),
                         unsupported=int(((count==0)&hidden).sum()))


def visible(z,ids,labels,decoder,shots=16):
    """Use the previous model's original output projection to decode x.

    Names with 192 examples are separated by exposure count, not their
    numerical value or a supplied parent id. No raw x, role or mask enters.
    """
    words,counts = np.unique(ids,return_counts=True)
    novel = words[counts==192]
    assert novel.shape==(16,)
    take = np.isin(ids,novel)
    x = (z[take] @ decoder.T).argmax(1)-55
    assert x.min()>=0 and x.max()<16
    lookup = np.searchsorted(novel,ids[take])
    y = labels[take]
    tables = np.zeros((16,16,16),int)
    n = 192*shots
    np.add.at(tables,(lookup[:n],x[:n],y[:n]),1)
    # Majority across distinct presentations defeats isolated reader errors.
    cutoff = shots//2+1
    counts = tables.max(2)
    obs = np.where(counts>=cutoff,tables.argmax(2),-1)
    return novel,obs,int(n-np.where(counts>=cutoff,counts,0).sum())


def certify(tag,out):
    import torch
    torch.set_num_threads(1)
    out.mkdir(parents=True)
    input_key = 'inputs/'+tag
    strict(['um1217_inputs_ss_reader','um1217_inputs_'+tag,'um1217_u53'],out/'access.json')
    manifest = verify(input_key)
    assert manifest['kind']=='compose'
    reader = verify('inputs/ss_reader')
    report = {}
    for obj in manifest['records']:
        w = obj['w']
        src, = [s for s in reader['records'] if s['world']==obj['lector']]
        assert src['sha']==sha(src['checkpoint'])
        ck = torch.load(src['checkpoint'],map_location='cpu',weights_only=False)
        W = ck['model']['lm_head.weight'].float().numpy()
        v = np.load(ROOT/input_key/f'w{w}.npz')
        rows = v['train_rows']
        names = v['names'][v['train_plan']]
        frozen = np.load(ROOT/'inputs/ss_reader'/f"w{obj['lector']}.npz")['train'][rows]
        assert digest(rows,names)==obj['train']
        report[w] = {}
        for cell in CELLS:
            labels = v[cell][v['train_plan'],v['train_raw']]
            assert digest(labels)==obj['targets'][cell]
            # Solver receives only opaque words, training features, answer labels,
            # and the old, pre-policy projection. Truth is scored afterwards.
            novel,obs,errors = visible(frozen,names,labels,W)
            prediction,meta = solve(obs)
            ix = np.argsort(v['names'])[novel]
            actual = v[cell][ix]
            missing = ~v['allowed'][ix-4]
            assert np.array_equal(missing,obs==-1)
            assert np.array_equal(obs[~missing],actual[~missing])
            certified = prediction>=0
            assert np.array_equal(prediction[certified],actual[certified])
            assert not meta['unsupported']
            report[w][cell] = dict(**meta,reader_disagreements=errors,
                                  correct=int((prediction[missing]==actual[missing]).sum()),
                                  **obj['audit']['composition'][cell])
            np.savez(out/f'w{w}_{cell}.npz',visible=obs,name=novel,prediction=prediction,actual=actual)
            print('oracle',w,cell,meta,errors,flush=True)
    shutil.copyfile(HERE/'ss_certify.py',out/'ss_certify.py')
    save(out/'report.json',report)
    seal(out,dict(dataset=tag,data_hash=sha(ROOT/input_key/'manifest.json'),
                  checked=len(report)*len(CELLS),all_identified=all(x['unique']==64 for q in report.values() for x in q.values())))


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('tag')
    o = a.parse_args()
    certify(o.tag,ROOT/'certificates'/o.tag)

