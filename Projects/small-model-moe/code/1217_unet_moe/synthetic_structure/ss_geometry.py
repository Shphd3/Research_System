"""After-training diagnosis. Compare through-line mass to fitted function-specific transitions."""
import argparse
from itertools import permutations
import shutil
import pandas as pd
import torch
from ss_tasks import *


def report(tag):
    torch.set_num_threads(1)
    root = ROOT/'analysis'/(tag+'_geometry')
    root.mkdir(parents=True)
    src = ROOT/tag
    slug = read(src/'config.json')['data']
    manifest = read(src/'manifest.json')
    rows = []
    for r in manifest['records']:
        d = src/'train'/r['name']
        if not (d/'geometry.npz').exists(): continue
        w = r['w']
        task = np.load(ROOT/'inputs'/slug/f'w{w}.npz')
        c = int(r['cell'][1])
        correct = task['delta'][c]
        g = task['g']
        pred = torch.load(d/'final.pt',map_location='cpu',weights_only=False)['outputs']
        with np.load(d/'geometry.npz') as values:
            for key in values.files:
                phase = key.split('_')[0]
                transition = values[key]
                np.testing.assert_allclose(transition.sum(2),1.,atol=2.e-6)
                top = transition.argmax(2)
                record = dict(tag=tag,w=w,mode=r['mode'],cell=r['cell'],phase=phase,
                              copy=float(np.mean(top==np.arange(16))),
                              diagonal=float(np.diagonal(transition,axis1=1,axis2=2).mean()),
                              confidence=float(transition.max(2).mean()))
                if phase!='initial':
                    sub = pred[phase]
                    pick = sub['soft_routes'][8192::512,4:].argmax(1)
                    record.update(realized=(top[pick]==correct).mean(),
                                  direct_new=sub['direct'][8192:].astype('f4').mean(),
                                  direct_old=sub['direct'][:8192].astype('f4').mean())
                if c:
                    quality = np.mean(top[:,None,:]==correct[None,:4,:],axis=2)
                    # Deliberately optimistic matched score. Do not use for inference.
                    record['fit_ceiling'] = max(quality[np.arange(4),list(p)].mean()
                                                for p in permutations(range(4)))
                rows.append(record)
    t = pd.DataFrame(rows)
    t.to_csv(root/'geometry.csv',index=False)
    t.groupby(['cell','mode','phase']).mean(numeric_only=True).to_csv(root/'means.csv')
    shutil.copyfile(HERE/'ss_geometry.py',root/'ss_geometry.py')
    seal(root,dict(tag=tag,hash=sha(src/'manifest.json')))


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('tag')
    report(a.parse_args().tag)

