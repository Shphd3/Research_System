"""Recount the exact raw point estimates from immutable per-run score files before document CIs."""
from pathlib import Path
import csv, json, sys, statistics, hashlib, math
from concurrent.futures import ThreadPoolExecutor
from util import ROOT,sha,save,seal,HERE
from real_results import dump

def review(stage):
    home=ROOT/'remote'/stage
    base=home/'results'
    assert (base/'DONE').is_file()
    plan=home/'release'/(stage+'.json')
    spec=json.load(open(plan))
    seeds=spec['seeds']
    arms=spec['contrast_keys']
    assert set(arms)==set(sum(spec['queues'],[]))
    src=base/'eval'
    m=json.load(open(src/'manifest.json'))
    table=json.load(open(base/'train'/'manifest.json'))['files']
    assert m['training_runs']==len(arms)*len(seeds)
    assert json.load(open(home/'execution_certificate.json'))['job']['state']=='SUCCEEDED'
    keys=['all','freq','tail','tail_seen','tail_new','new']
    def load(task):
        i,j=task
        name=f's{j}_{arms[i]}/metrics.json'
        before=base/'train'/name
        assert sha(before)==table[name] and sha(src/name)==m['files'][name]
        g=json.load(open(before));z=json.load(open(src/name))
        assert g['seed']==j and z['arm']==arms[i]==g['model']['arm']
        assert z['checkpoint_sha']==g['checkpoint']['sha256']
        assert g['budget']==g['checkpoint']['tokens']==g['tensorboard']['last_token']
        assert z['next_distribution_shift']<1e-5
        rec=dict(id=i,seed=j,arm=arms[i],params=g['params'],seconds=g['train_seconds'],tokens=g['budget'],
            stream=g['stream_sha256'],trunk=g['trunk_sha256'])
        for k in keys:
            score=z['text']['raw'][k]
            assert math.isfinite(score['nll'])
            rec[k]=score['nll'];rec['n_'+k]=score['n']
        return rec
    with ThreadPoolExecutor(max_workers=4) as pool:
        data=list(pool.map(load,[(i,s) for i in range(len(arms)) for s in seeds]))
    for s in seeds:
        rows=[r for r in data if r['seed']==s]
        assert len({r['stream'] for r in rows})==1 and len({r['tokens'] for r in rows})==1
        for paired in [True,False]:
            assert len({r['trunk'] for r in rows if ('pairedwidth' in r['arm'])==paired})<=1
    assert len({r['stream'] for r in data})==len(seeds)
    counts={}
    for k in keys:
        ns={r['n_'+k] for r in data};assert len(ns)==1
        counts[k]=ns.pop()
    avg=[]
    for i,a in enumerate(arms):
        rows=[r for r in data if r['id']==i]
        avg.append(dict(id=i,arm=a,**{k:statistics.mean(r[k] for r in rows) for k in keys+['seconds','params']}))
    dest=ROOT/(stage+'_initial_means');dest.mkdir()
    dump(dest/'detail.csv',data);dump(dest/'average.csv',avg)
    save(dest/'totals.json',counts)
    import shutil
    shutil.copy(__file__,dest)
    seal(dest,dict(plan=sha(plan),source=sha(src/'manifest.json'),purpose="raw point estimates, no CI"))
    print(counts,flush=True)

if __name__=='__main__':review(sys.argv[1])

