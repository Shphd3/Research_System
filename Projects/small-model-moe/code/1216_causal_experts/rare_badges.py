"""Paired changes to TRAINING examples. Preserve all held out stories and queries verbatim."""
from util import ROOT,HERE,np,json,shutil,sha,seal,save
from data_badge import (VOCAB,ANS_POS,_compute_counts_and_groups,_sample_normal_sample,_render_doc)
from real_results import verify
from registry import register
import sys,random

def convert(world,ratio=32):
    assert ratio in (8,16,32,64)
    name='corpus_rare'+str(ratio)+'w'+str(world)
    origin=ROOT/('corpus_badge'+str(world))
    m=verify(origin)
    assert m['world']==world and m['kind']=='badge' and m['train']==65536
    assert sha(origin/'data_badge.py')==sha(HERE/'data_badge.py')
    assert list(VOCAB)==json.load(open(origin/'vocab.json'))
    raw=np.load(origin/'train.npy')
    a=np.load(origin/'train_meta.npy')
    train=raw.copy();meta=a.copy()
    assert np.bincount(a[:,0]).tolist()==[49152,8192,8192]
    words=(VOCAB.index('badge'),VOCAB.index('flag'))
    forbidden={row[:ANS_POS].tobytes() for data in ('train','dev','eval')
               for row in np.load(origin/(data+'.npy'))}
    rng=np.random.default_rng(5341200+world)
    ordinary=random.Random(43518+world)
    correction={}
    for task,q in [(1,0),(2,1)]:
        idx=np.flatnonzero(a[:,0]==task)
        assert np.all(raw[idx,31]==words[q])
        permutation=rng.permutation(idx)
        keep=32768//ratio
        exposure=np.unique(raw[permutation[:keep],34],return_counts=True)[1]
        assert len(exposure)==32
        correction[str(task)]=dict(min=int(exposure.min()),max=int(exposure.max()),mean=float(exposure.mean()),
                                    left=keep)
        for i in permutation[keep:]:
            for _ in range(512):
                op,verb,qf,profs,tools,ans=_sample_normal_sample(ordinary,q)
                x=np.array(_render_doc(op,verb,qf,q,profs,tools,ans),dtype=raw.dtype)
                key=x[:ANS_POS].tobytes()
                if key not in forbidden:break
            else:raise RuntimeError('Exhausted unique samples')
            forbidden.add(key)
            train[i]=x;meta[i]=[0,ANS_POS,-1,-1]
    changed=(a[:,0]!=meta[:,0])
    assert (train!=raw).any(1).sum()==int(changed.sum())==16384-65536//ratio
    assert np.array_equal(raw[~changed],train[~changed]) and np.array_equal(raw[:,31],train[:,31])
    assert np.bincount(meta[:,0]).tolist()==[65536-65536//ratio,32768//ratio,32768//ratio]
    counts,groups=_compute_counts_and_groups(train,len(VOCAB))
    folder=ROOT/name
    folder.mkdir()
    for f in ('truth.json','vocab.json','dev.npy','eval.npy','dev_meta.npy','eval_meta.npy','data_badge.py','util.py'):
        shutil.copyfile(origin/f,folder/f)
        assert sha(folder/f)==sha(origin/f)
    for key,v in [('train',train),('train_meta',meta),('counts',counts),('groups',groups),('changed',changed)]:
        np.save(folder/(key+'.npy'),v)
    shutil.copy(HERE/'rare_badges.py',folder)
    seal(folder,dict(kind='badge',world=world,span=m['span'],vocab=m['vocab'],train=65536,dev=m['dev'],eval=m['eval'],
       basis=sha(origin/'manifest.json'),exception_reciprocal=ratio,exposure=correction,changes=int(changed.sum())))
    print(name,correction,flush=True)
    register(name)
if __name__=='__main__':
    for w in sys.argv[1:]:convert(int(w))

