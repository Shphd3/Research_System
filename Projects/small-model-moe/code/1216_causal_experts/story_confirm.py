"""Three independent training seeds, fixed pairs, novel layout controls and direct replay."""
from util import *
import csv
import torch
import sys
from measure import evaluate,datasets
from confirm import restore,move_prior
from audit_story import random_pairs
from data_story import build_vocab,OPENINGS,NAMES,ITEMS

def translated(pack):
    data,_,meta=pack
    a=data.cpu().numpy().copy()
    m=meta.cpu().numpy().copy()
    names,v=build_vocab()
    assert all(len(t)==5 for t in OPENINGS)
    for row,info in zip(a,m):
        if info[0]==0:continue
        before=row.tolist()[:info[1]+2]
        assert all(names[before[i]] in NAMES and names[before[i+3]] in ITEMS for i in (6,11,16,21))
        adjusted=before[:6]
        for i in (6,11,16,21):
            adjusted+=before[i:i+1]+[v['usually']]+before[i+1:i+5]
        adjusted+=before[26:]
        assert len(adjusted)<=len(row) and len(adjusted)==len(before)+4
        row[:len(adjusted)]=adjusted
        info[1]+=4
        assert row[info[1]]==before[-2]
    return torch.tensor(a,device=data.device),None,torch.tensor(m,device=meta.device)

class Protected:
    def __init__(self,m):self.m=m
    def __getattr__(self,name):return getattr(self.m,name)
    def predict(self,x,disable=()):
        return move_prior(self.m.predict(x,disable),-1.)

def metrics(r):
    return {k:r[k]['pair'] for k in ('usual','forward','reverse')}|dict(nll=r['nll'],macro=r['macro_pair'])

def main(stage):
    torch.backends.cudnn.deterministic=True
    source=ROOT/stage
    for folder in [source,ROOT/'story']:
        assert all(sha(folder/k)==v for k,v in json.load(open(folder/'manifest.json'))['files'].items())
    out=ROOT/(stage+'_report')
    out.mkdir()
    for name in ['story_confirm.py','measure.py','audit_story.py']:shutil.copy(HERE/name,out/name)
    rowlist=[]
    standard=datasets('story','eval','cuda')
    iid=random_pairs(8192,seed=195731)
    mod=translated(standard)
    for part,ds in [('random',iid),('shifted',mod)]:
        np.savez(out/(part+'_inputs.npz'),rows=ds[0].cpu().numpy(),meta=ds[2].cpu().numpy())
    recorded=set(a.tobytes() for a in np.load(ROOT/'story/train.npy'))
    for pack in [standard,iid,mod]:
        a=pack[0].cpu().numpy()
        assert not any(s.tobytes() in recorded for s in a.astype('uint16'))
        for ind,v in enumerate(pack[2].cpu().numpy()[::2]):
            i=ind*2
            assert np.array_equal(np.sort(a[i,:v[1]]),np.sort(a[i+1,:v[1]]))
            assert (a[i,v[1]]==a[i+1,v[1]])==(v[0]==0)
    sets={}
    for run in sorted(source.glob('s*/metrics.json')):
        r=json.load(open(run))
        key=(r['stream_sha256'],r['trunk_sha256'],r['updates'],r['budget'])
        assert sets.setdefault(r['seed'],key)==key
        assert r['updates']==1024 and r['budget']==2402881
        assert r['budget']==r['tensorboard']['last_token']==r['checkpoint']['tokens']
        assert len(r['history'])==5
    details={}
    for run in sorted(source.glob('s*/metrics.json')):
        r=json.load(open(run));tag=run.parent.name
        arm=r['model']['arm']
        m=restore(run.parent)
        specs=[('eval',standard,()),('random',iid,()),('shifted',mod,())]
        if m.parts or arm=='cplm' or arm.endswith('_cplm'):specs += [('fixed',standard,()),('fixed_shifted',mod,())]
        if m.grid:specs += [('no_grid',standard,['grid'])]
        if m.feedback:specs += [('no_feedback',standard,['feedback'])]
        if getattr(m,'editors',0):
            specs += [('public_only',standard,['memory','edit']),('no_address',standard,['memory']),
                      ('no_edit',standard,['edit'])]
        elif m.parts or arm=='cplm' or arm.endswith('_cplm'):specs += [('public_only',standard,['memory'])]
        result={}
        for name,pack,flags in specs:
            res=evaluate(Protected(m) if name.startswith('fixed') else m,pack,128,disable=flags,output=out/(tag+'_'+name+'.npz'))
            result[name]=res
            rowlist.append(dict(arm=arm,seed=r['seed'],mode=name,params=r['params'],
                                train_time=r['train_seconds'],**metrics(res)))
        if m.grid:result['weights']=(16*m.offsets.detach()[:,0]).cpu().tolist()
        print(tag,*['%s=%.4f'%(k,result[k]['macro_pair']) for k in ('eval','random','shifted')],flush=True)
        details[tag]=result
    save(out/'details.json',details)
    with (out/'seeds.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rowlist[0]));wr.writeheader();wr.writerows(rowlist)
    summary={}
    for arm in sorted(set(r['arm'] for r in rowlist)):
        summary[arm]={}
        for mode in sorted(set(r['mode'] for r in rowlist if r['arm']==arm)):
            active=[r for r in rowlist if r['arm']==arm and r['mode']==mode]
            assert len(active)==len(sets)
            summary[arm][mode]={k:float(np.mean([r[k] for r in active])) for k in ('macro','usual','forward','reverse','nll','params','train_time')}
    save(out/'summary.json',summary)
    seal(out,dict(run=stage,seeds=list(sets),train=sha(source/'manifest.json')))
if __name__=='__main__':main(sys.argv[1])

