"""Check a completed snapshot against its declared start, schedules and outputs."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root.parent/'registered'/root.name))
from world import World
from telemetry import check_events


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    assert (root/'DONE').exists()
    rates=read(root/'rates.json')
    dev_only=(root/'DEV_ONLY').exists()
    mix=read(root/'mix.json')
    folders=sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit())
    assert len(folders)==(4 if dev_only else 12)
    assert len((root/'devices.csv').read_text().splitlines())==5
    count=0
    starts=[]
    checkpoints=[]
    loads=[]
    for folder in folders:
        seed=int(folder.name)
        w=World(seed,'cpu')
        manifest=read(folder/'warm/manifest.json')
        for k in ('stream','discovery','bank','answers','exposures','rare'):
            assert w.manifest()[k]==manifest[k]
        dev=seed<2026121551
        if dev:
            expected={'warm',*[f'mix{lr}' for lr in (.0003,.001,.003)],
                      *[f'{k}_shared_{lr}' for k in 'qkvo' for lr in (.03,.1,.3)]}
        else:
            expected={'warm','mix'+str(mix['lr']),
                      *[f'{k}_{mode}_{rates[k]}' for k in 'qkvo' for mode in ('shared','half','split','random')]}
        assert {d.name for d in folder.iterdir() if d.is_dir()}==expected
        mixdir=folder/('mix'+str(mix['lr']))
        start=read(mixdir/'result.json')['curve']['640']
        starts.append(dict(seed=seed,old=start['old_acc'],tail=start['macro_acc']))
        for name in sorted(expected):
            d=folder/name
            warm=name=='warm'
            step=256 if warm else 640 if name.startswith('mix') else 128
            record=read(d/('warm.json' if warm else 'result.json'))
            count+=1
            assert record['tokens']==step*896 and record['step']==step
            assert np.isfinite(record['loss' if warm else 'train_loss'])
            checks=check_events(d,step,step*896)
            assert checks==record['events']
            p=d/('warm.pt' if warm else 'final.pt')
            obj=torch.load(p,weights_only=True,map_location='cpu')
            assert obj['seed']==seed and obj['step']==step and obj['tokens']==step*896
            if step==128:
                assert abs(start['tail']-record['curve']['0']['tail'])<1e-5
                assert abs(start['old']-record['curve']['0']['old'])<1e-5
                assert obj['D'].isfinite().all() and obj['D'].norm()>0
                assert obj['lookup'].shape==(768,2)
                if obj['mode'] in ['split','random']:
                    assert obj['D'].shape==(4,96,96)
                    lookup=obj['lookup'].reshape(192,4,2)
                    assert (lookup==lookup[:,:1]).all()
                    if obj['mode']=='split':
                        for z in w.rare:
                            keys=lookup[w.reg[w.reg%16==z%16]]
                            assert not torch.isin(keys,lookup[z,0]).any()
                    counts=torch.bincount(obj['lookup'][w.stream[-128:].flatten()].flatten(),minlength=4)
                    loads.append(dict(seed=seed,block=obj['block'],mode=obj['mode'],calls=counts.tolist()))
                else:
                    assert obj['D'].shape==(1,96,96)
            else:
                assert all(t.isfinite().all() for t in obj['model'].values())
            checkpoints.append(dict(path=str(p.relative_to(root)),sha256=digest(p)))
    assert mix['valid']==sum(s['old']>=.95 and s['tail']>=.7 for s in starts[:4])
    return dict(folders=len(folders),runs=count,starts=starts,loads=loads,models=checkpoints)


if __name__=='__main__':
    torch.set_num_threads(1)
    report=verify()
    print(report['folders'],report['runs'],len(report['loads']))
    (root.parent/('checked-'+root.name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
