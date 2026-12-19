"""Offline latent alignment audit. True world labels only enter the scoring functions."""
import argparse
from itertools import permutations
import shutil
import pandas as pd
import torch
from ss_tasks import *

PERMS = np.asarray(list(permutations(range(4))))


def align(key,group,p):
    # Compare to the true hidden function only after routing; never pick a
    # permutation from the family that is going to be scored.
    equal = PERMS[:,group]==key
    full = int(equal.sum(1).max())
    val = 0.
    for i in range(4):
        held = p==i
        fits = equal[:,~held].sum(1)
        val += equal[fits==fits.max()][:,held].sum(1).mean()
    return full/16.,val/16.


def one(path,rec,task,slug):
    f = path/'train'/rec['name']/'final.pt'
    assert sha(f)==rec['sha']
    ck = torch.load(f,map_location='cpu',weights_only=False)
    a = ck['outputs']
    if 'hard_pred' not in a['x16']: return []
    label = task[rec['cell']][task['test_plan'],task['test_raw']]
    old = task['test_plan']<4
    tail = ~old
    taught = task['allowed'][task['test_plan']-4,task['test_raw']]&tail
    zero = ~taught&tail
    flip = task['role_'+rec['cell']][task['test_plan'],task['test_raw']]==1
    p,g = task['p'],task['g']
    first = (a['old']['hard_pred']==label)&old
    learned = (a['x16']['hard_pred']==label)&taught
    ix = np.r_[np.arange(4)*2048,8192+np.arange(16)*512]
    rows = []
    for name,sub in a.items():
        keys = sub['soft_routes'][ix].astype('f4').reshape(20,2,4)
        # Every occurrence of a name receives the same routes in these arms.
        assert np.array_equal(keys[task['test_plan']].reshape(-1,8),sub['soft_routes'])
        guessed = keys.argmax(-1)
        hits = (guessed[4:,0]==guessed[p,0])
        best,heldout = align(guessed[4:,1],g,p)
        hitprob = keys[4:,0][np.arange(16),guessed[p,0]]
        right = sub['hard_pred']==label
        vals = {maskname:float(right[mask].mean()) for maskname,mask in dict(
            hard_seen=taught,hard_zero=zero,hard_base=zero&~flip,hard_change=zero&flip,
            hard_old=old).items()}
        # A degenerate assignment has a high nominal match score, so report
        # how many distinct parent routes are present as well as chance.
        selections = guessed[4:,0]
        nominal = np.mean(selections[:,None]==guessed[None,:4,0])
        rows.append(dict(tag=slug,mode=rec['mode'],w=rec['w'],cell=rec['cell'],phase=name,
                          old_paths=len(np.unique(guessed[:4,0])),
                          new_paths=len(np.unique(guessed[4:,0])),change_paths=len(np.unique(guessed[4:,1])),
                          p_match=hits.mean(),p_prob=hitprob.mean(),p_blind=nominal,
                          g_best=best,g_new_parent=heldout,**vals,
                          hard_old_lost=int((first&~right).sum()),hard_old_den=int(first.sum()),
                          hard_new_lost=int((learned&~right).sum()),hard_new_den=int(learned.sum()),
                          hot_old=float(sub['direct'][old].astype('f4').mean()),
                          hot_new=float(sub['direct'][tail].astype('f4').mean())))
    return rows


def report(tag,modes):
    torch.set_num_threads(1)
    root = ROOT/'analysis'/(tag+'_routes')
    root.mkdir(parents=True)
    path = ROOT/tag
    src = read(path/'config.json')['data']
    data = verify('inputs/'+src)
    rows = []
    for rec in read(path/'manifest.json')['records']:
        if rec['mode'] not in modes: continue
        task = np.load(ROOT/'inputs'/src/f"w{rec['w']}.npz")
        rows.extend(one(path,rec,task,tag))
    x = pd.DataFrame(rows)
    x.to_csv(root/'routes.csv',index=False)
    x.groupby(['cell','mode','phase']).mean(numeric_only=True).to_csv(root/'means.csv')
    x.groupby(['cell','mode','phase'])[['hard_old_lost','hard_old_den','hard_new_lost','hard_new_den']].sum().to_csv(root/'counts.csv')
    shutil.copyfile(HERE/'ss_routes.py',root/'ss_routes.py')
    seal(root,dict(tag=tag,methods=modes,hash=sha(path/'manifest.json')))


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('tag')
    a.add_argument('modes',nargs='+')
    o = a.parse_args()
    report(o.tag,o.modes)

