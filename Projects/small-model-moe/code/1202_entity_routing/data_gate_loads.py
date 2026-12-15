"""Measure stochastic training and deterministic deployment occupancy from saved routes."""
import itertools
import json

import numpy as np


def count_summaries(home, train, val, panels):
    rows = []
    def save(track, arm, seed, phase, step, nsteps, table):
        table = np.asarray(table)
        n = int(table.sum())
        if not n:
            return
        counts = table.sum(axis=0)
        prob = counts[counts > 0] / n
        best = max(sum(table[f, p[f]] for f in range(4)) for p in itertools.permutations(range(4)))
        rows.append(dict(track=track, arm=arm, seed=seed, phase=phase, step=step,
                         steps_in_window=nsteps, n=n, **{f'leaf{i}': int(counts[i]) for i in range(4)},
                         entropy_0_to_1=float(-np.sum(prob*np.log(prob)) / np.log(4)),
                         most_used_fraction=float(counts.max()/n), best_bijection_in_this_cohort=float(best/n)))
    def counts(family, route):
        matrix = np.zeros((4,4), dtype=np.int64)
        np.add.at(matrix,(family.ravel(),route.ravel()),1)
        return matrix
    for seed in (17,29,43):
        q = home/'qwen'/f'experts_{seed}'
        trainfile = q/'training_routes.npz'
        if trainfile.is_file():
            with np.load(trainfile) as z:
                nstep = len(z['step'])
                for arm in ('oracle','gate','random_oracle','random_gate'):
                    r = z[arm]; ids = z['row_id']
                    for t in range(0,nstep,50):
                        select=slice(t,min(t+50,nstep))
                        save('qwen',arm,seed,'training realized assignments',t+len(r[select]),len(r[select]),
                             counts(train['family_id'][ids[select]],r[select]))
            f=q/'validation.json'
            if f.is_file():
                for rec in json.loads(f.read_text()):
                    if 'route_confusion' in rec:
                        save('qwen',rec['arm'],seed,'deterministic validation or matched control',
                             rec['step'],1,rec['route_confusion'])
            for d in (0,128,256):
                fp=q/f'd{d}_orig.npz'
                if not fp.is_file(): continue
                panel=panels['orig',d]
                with np.load(fp) as z:
                    for arm in ('readout','oracle','gate','random_oracle','random_gate'):
                        route=z[arm+'__route'];f=panel['family_id'];freq=panel['frequency']
                        for scope,mask in [('all',freq>=0),('high',freq==16),('rare',freq==1)]:
                            save('qwen',arm,seed,f'held-out {scope} +{d}',400,1,counts(f[mask],route[mask]))
        for path in (home/'micro').glob(f'*_{seed}'):
            fp=path/'route_schedule.npz'
            if not fp.is_file(): continue
            cfg=json.loads((path/'config.json').read_text()); arm=cfg['arm']
            if arm in ('G1','G2'): continue
            with np.load(fp) as z:
                tr=z['train']; nstep,bs=tr.shape;n=len(train['row_id'])
                gen=np.random.default_rng(seed)
                ids=np.concatenate([gen.permutation(n) for _ in range((tr.size+n-1)//n)])[:tr.size].reshape(tr.shape)
                for t in range(0,nstep,50):
                    select=slice(t,min(t+50,nstep))
                    save('micro',arm,seed,'training realized assignments',t+len(tr[select]),len(tr[select]),
                         counts(train['family_id'][ids[select]],tr[select]))
                for k in z.files:
                    if k.startswith('val_'):
                        route=z[k]
                        save('micro',arm,seed,'deterministic validation or matched control',int(k[4:]),1,
                             counts(val['family_id'],route))
            for d in (0,128,256):
                file=path/'predictions'/f'orig_{d}.npz'
                if not file.is_file(): continue
                with np.load(file) as a:
                    r=a['route']; f=a['family']; freq=a['freq']
                    for scope,mask in [('all',freq>=0),('high',freq==16),('rare',freq==1)]:
                        save('micro',arm,seed,f'held-out {scope} +{d}',nstep,1,counts(f[mask],r[mask]))
    return rows
