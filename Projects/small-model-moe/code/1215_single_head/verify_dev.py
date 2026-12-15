"""Read back the post-gate development extension. No confirmation IDs are read."""
import json
import os
import sys
from pathlib import Path
import hashlib
import numpy as np
import torch

root=Path(sys.argv[1]).resolve()
old=root.parent/'r1'
os.environ.update(DEVICE='cpu',OUT=str(root))
sys.path.insert(0,str(root.parent/'registered'/root.name))
from extend import extra
from run import read, check_events, World, routes, TOKEN


def verify():
    assert (old/'DEV_ONLY').exists() and (root/'DONE').exists()
    assert 'smoke PASS cuda' in (root/'smoke.log').read_text()
    rates=read(old/'rates.json')
    report=dict(states=[],loads=[],replay_max=0.,resume_max=0.,raw_tokens=0)
    for label in ('early','long'):
        folders=sorted((root/label).iterdir())
        assert [int(f.name) for f in folders]==list(range(2026121501,2026121505))
        for d in folders:
            assert (d/'DONE').exists()
            orig=old/d.name
            w=World(int(d.name),'cpu')
            initial=read(d/'start.json')
            base=read(orig/'mix0.001/result.json')['curve']['640']
            if label=='long':
                assert read(d/'mix0.001/extra_streams.json')==[extra(w,j)[1] for j in (1,2,3)]
                assert read(orig/'directions.json')==read(d/'directions.json')
                previous=read(d/'mix0.001/result.json')['curve']['640']
            else:
                previous=initial
            for key in ('old','tail','general','macro_acc'):
                report['resume_max']=max(report['resume_max'],abs(base[key]-previous[key]))
            names={k+'_'+mode+'_'+str(lr) for k,lr in rates.items()
                   for mode in ('shared','half','split','random')}
            if label=='long':
                names.add('mix0.001')
            assert names=={p.name for p in d.iterdir() if p.is_dir()}
            for name in sorted(names):
                folder=d/name
                p=folder/'final.pt'
                s=torch.load(p,weights_only=True,map_location='cpu')
                r=read(folder/'result.json')
                steps=2560 if name.startswith('mix') else 128
                assert r['seed']==s['seed']==w.seed and r['step']==s['step']==steps
                assert r['tokens']==s['tokens']==steps*TOKEN
                report['raw_tokens']+=(steps-640 if steps>128 else steps)*TOKEN
                assert np.isfinite(r['train_loss'])
                assert check_events(folder,steps,steps*TOKEN)==r['events']
                if steps==128:
                    assert all(abs(initial[k]-r['curve']['0'][k])<1.e-5 for k in ('old','tail','general','macro_acc'))
                    assert torch.equal(s['lookup'],routes(w,s['mode']))
                    assert torch.isfinite(s['D']).all() and s['D'].norm()>0
                    assert s['D'].shape==(4 if s['mode'] in ('split','random') else 1,96,96)
                    if s['mode'] in ('split','random'):
                        ids=s['lookup'][w.stream[-128:].flatten()]
                        calls=torch.bincount(ids.flatten(),minlength=4)
                        assert calls.sum()==2*128*64
                        report['loads'].append([label,w.seed,s['block'],s['mode'],calls.tolist()])
                    if label=='early' and s['mode']=='shared':
                        ref=read(orig/name/'result.json')['curve']
                        for j in ref:
                            for key in ('old','tail','general','macro_acc'):
                                report['replay_max']=max(report['replay_max'],abs(ref[j][key]-r['curve'][j][key]))
                else:
                    assert all(t.isfinite().all() for t in s['model'].values())
                    assert all(int(st['step'])==2560 for st in s['opt']['state'].values())
                    assert r['resumed']
                report['states'].append(dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    assert report['resume_max']<1e-5 and report['replay_max']<1e-5 and len(report['states'])==132
    return report


if __name__=='__main__':
    torch.set_num_threads(1)
    result=verify()
    print(len(result['states']),result['resume_max'],result['replay_max'],result['raw_tokens'])
    (root.parent/('checked-'+root.name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
