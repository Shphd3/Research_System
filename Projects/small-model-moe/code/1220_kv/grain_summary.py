"""Paired, cluster-level bootstrap of E13 results. Run on frozen saved arrays only."""
import os, json, csv
from pathlib import Path
import numpy as np
p=Path(os.environ['GG'])
root=Path(os.environ['R'])
def intervals(a):
    n=len(a);rng=np.random.default_rng(1220)
    b=np.vstack([a[rng.integers(n,size=(250,n))].mean(1) for _ in range(40)])
    return np.vstack((a.mean(0),np.quantile(b,[.025,.975],axis=0))).T.tolist()
def wrap(names,a):
    assert a.shape[1]==len(names) and np.isfinite(a).all()
    return dict(zip(names,intervals(a)))
def real(arm):
    f=np.load(p/(arm+'_real.npz'))
    assert f['nll'].shape==(28,384,32) and np.array_equal(f['rows'],np.load(Path(os.environ['Z'])/'data/test_384.npy')[-384:,:161])
    d=dict(zip(f['names'],f['nll'].mean(2,dtype='f8')))
    effect={k:v-d['native'] for k,v in d.items()}
    effect['native']=d['native']
    effect['I']=d['swapV6']-d['swap']-effect['V6_128']
    for w in [0,1,2,4,6]:
        effect['KminusV'+str(w)]=d[f'K{w}_128']-d[f'V{w}_128']
    return wrap(effect.keys(),np.stack(list(effect.values()),axis=1))
def sem(arm,task):
    f=np.load(p/f'{arm}_{task}.npz')
    a=f['logits'].astype('f8')
    assert a.shape==(1536,11,2 if task=='bind' else 4)
    ix=np.arange(1536)
    gap=a[ix,:,f['ans']]-a[ix,:,f['other']]
    hit=a[:,0].argmax(1)==f['ans']
    diff=gap[:,0:1]-gap[:,1:]
    mat=np.column_stack((hit,gap[:,0],diff)).reshape(24,64,12).mean(1)
    return wrap(['accuracy','margin',*f['names'][1:]],mat)
def geometry(arm):
    z=np.load(p/f'{arm}_vec.npy').astype('f8').reshape(24,16,2,2,10,4,2,128)
    keys=list(np.load(p/f'{arm}_bind.npz')['names'][1:])
    assert np.max(abs(z[:,:,:,0]-z[:,:,:,1]))<1e-4
    z=z/np.linalg.norm(z,axis=-1,keepdims=True)
    # group x (topic,wording) x name order x question x write-side x head x cue
    bind=(.5*((z[:,:,0]-z[:,:,1])**2).sum(-1)).mean((1,2,4,5))
    z=z.transpose(0,4,1,2,3,5,6,7).reshape(24,10,16,-1)
    dist=1-(z@z.swapaxes(-2,-1))/32
    t=np.arange(16)//4
    same=(t[:,None]==t)&~np.eye(16,dtype=bool)
    other=t[:,None]!=t
    s=dist[:,:,same].mean(-1);o=dist[:,:,other].mean(-1)
    x=o-s
    pair=x[:,[8,9]]-x[:,[2,3]]
    return {k:wrap(keys,a) for k,a in [('relation',bind),('same_topic',s),('cross_topic',o),('topic_geom',x)]}|{'topic6minus1':wrap(['K','V'],pair)}
def main():
    result={}
    for a in ('full','latest'):
        result[a]=dict(real=real(a),bind=sem(a,'bind'),topic=sem(a,'topic'),**geometry(a))
    (root/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    with open(root/'metrics.csv','w') as f:
        w=csv.writer(f);w.writerow(['arm','metric','write','mean','lo95','hi95'])
        for a,t in result.items():
            for k,d in t.items():
                for key,r in d.items():w.writerow([a,k,key,*r])
if __name__=='__main__':main()
