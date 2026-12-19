"""Independent NumPy reconstruction from the saved weights. No calls to training or score.py."""
import sys
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import expit, softmax
import torch

from panels import ROOT, sha


def bank(params,base):
    d=2**np.arange(8)
    code=2*((base[:,None]//d)%2)-1
    logits=2*code[None]+code@params['delta']
    return np.vstack((base, (logits>0)@d))


def router(params,features,offset=0.,history=False,center=None):
    pref='router.base.' if history else 'router.'
    def affine(a,name):
        key=pref+name+'.'
        return a@params[key+'weight'].T+params[key+'bias']
    if history:
        q=affine(features,'proj')
        features=(q*expit(q)).mean(1)
    z=affine(features,'head')
    if center is not None:
        z[:,1:]=affine(features-center,'head')[:,1:]
    p=expit(z[:,:1]+offset)
    return np.concatenate([p,(1-p)*softmax(z[:,1:],axis=1)],axis=1)


def location(row,stage,name):
    return ROOT/stage/f"{row['seed']}_{row['case']}_{row['init']}"/name


def official(stage):
    return json.loads((ROOT/stage/'results.json').read_text())


def audit_files(stage):
    root=ROOT/stage
    man=json.loads((root/'manifest.json').read_text())
    if 'completed' in man:
        assert man['completed'] and sha(ROOT/man['dataset'].removeprefix('data_lr1216_')/'manifest.json')==man['dataset_hash']
        for p,h in man['hashes'].items():
            assert sha(root/'source'/p)==h
    def check(pair):
        f,h=pair
        assert sha(root/f)==h,f
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(check,man['files'].items()))
    print(stage,'hashes',len(man['files']),flush=True)


def data(stage,row,is_history):
    root=ROOT/('inputs' if is_history else ('robust_inputs' if stage=='confirm_stable' else 'prefix_inputs'))
    def part(name):
        return root/f"{row['seed']}_{row['case']}_{name}.npz"
    train=dict(np.load(part('train')))
    assert set(train)==({'j','y'} if is_history else {'j','y','h'})
    ballot=np.bincount((train['j']*256+train['y']).ravel(),minlength=65536).reshape(256,256)
    base=ballot.argmax(1)
    test=dict(np.load(part('query' if is_history else 'test')))
    assert np.array_equal(base,test['base'])
    if is_history:
        supp=dict(np.load(part('support')))
        assert not np.intersect1d(test['j'],supp['j']).size
        def expansion(a):
            return (a[...,None]>>np.arange(8))%2*2.-1
        x=expansion(base[supp['j']])
        y=expansion(supp['y'])
        features=np.concatenate([x,y-x],-1)
        seen=dict(np.load(part('test')))['g']
    else:
        assert len(set(map(bytes,train['h'])))==4096
        seen=test['train_g']
        features=test['h'].astype(float)
        assert set(map(bytes,train['h'])).isdisjoint(map(bytes,test['h']))
        if row['case']=='mixed':
            assert np.allclose(test['rotation'].T@test['rotation'],np.eye(16))
            # Recover the original bits solely for generator checks. Router still sees features.
            for k in ('h','style','swap'):
                old=test[k]@test['rotation'].T
                assert np.allclose(abs(old),1,atol=1.e-5)
                test[k]=np.sign(old).astype(np.int8)
            train['h']=np.sign(train['h']@test['rotation'].T).astype(np.int8)
        if row['case']!='random_key':
            active=test['g']>0
            for key in ['swap','style']:
                assert ((test['h']!=test[key]).sum(1)==1).all()
                assert set(map(bytes,train['h'])).isdisjoint(map(bytes,test[key][active]))
            assert set(map(bytes,test['h'][active]))==set(map(bytes,test['swap'][active]))
            obs=test['h'][:,test['perm'].argsort()]*test['signs'][test['perm'].argsort()]
            assert np.array_equal((obs[:,:4]>0).all(1),active)
            assert np.array_equal((obs[active,4:6]>0)@[1,2]+1,test['g'][active])
    assert not np.intersect1d(test['j'],train['j'][seen>0]).size
    # A ballot margin >1 proves the row-excluded default cannot change.
    best=np.sort(ballot,axis=1)[:,-2:]
    assert (np.diff(best,axis=1)>1).all()
    count=int((base[train['j']]==train['y']).sum())
    center=None
    if stage=='confirm_stable':
        prefix=dict(np.load(part('train')))['h'].astype(float)
        d=(train['y']^base[train['j']]).ravel()
        weights=np.array([int(n).bit_count() for n in d])
        center=np.average(prefix,axis=0,weights=weights)
    return features,base,test,sha(part('train')),count,center


def audit(stage):
    is_hist=stage in ('confirm_hist','confirm_other')
    arm='resid' if is_hist else 'strong'
    cache={}
    total=0
    for r in official(stage):
        path=location(r,stage,arm)
        pair=(r['seed'],r['case'])
        if pair not in cache:
            cache[pair]=data(stage,r,is_hist)
        h,base,test,digest,count,center=cache[pair]
        obj=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
        assert obj['input_sha256']==digest and obj['step']==96 and obj['tokens']==4096*96
        assert obj['seed']==r['seed']+r['init']*100000
        weights={k:v.numpy().astype(float) for k,v in obj['model'].items()}
        offset=obj['config'].get('bias',0.)
        if not is_hist:
            assert np.isclose(offset,2*np.log((count+.5)/(4096-count+.5)))
            with np.load(path/'frames.npz') as frames:
                for k in weights:
                    assert np.array_equal(weights[k],frames[k][-1])
        if center is not None:
            assert np.allclose(center,obj['config']['center'],atol=1e-6)
            assert np.array_equal(obj['config']['projection'],np.eye(16))
        probs=router(weights,h,offset,is_hist,center)
        outputs=bank(weights,base)
        chosen=probs.argmax(1)
        with np.load(path/'eval.npz') as saved:
            assert np.array_equal(chosen,saved['new'])
            assert np.array_equal(outputs,saved['pred'])
            assert np.allclose(probs,softmax(saved['final'],axis=-1),atol=2e-5)
        predictions=outputs[chosen[:,None],test['j']]
        changed=base[test['j']]!=test['y']
        acc=r['results'][arm]['new']
        assert int(changed.sum())==acc['n']
        assert int(((predictions==test['y']) & changed).sum())==acc['correct']
        assert np.isclose(acc['normal'],(predictions==test['y'])[test['g']==0].mean())
        total+=len(chosen)
    print(stage,'reconstructed',len(official(stage)),'primary checkpoints',total,'routes',flush=True)


if __name__=='__main__':
    for stage in sys.argv[1:]:
        audit_files(stage)
        if stage.startswith('confirm_'):
            audit(stage)

