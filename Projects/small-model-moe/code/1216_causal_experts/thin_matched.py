"""Remove half the exceptional stories, leaving *every* retained training row byte-identical."""
from util import ROOT,HERE,np,json,shutil,sha,seal,save
from data_badge import VOCAB,ANS_POS,_compute_counts_and_groups,_sample_normal_sample,_render_doc
from real_results import verify
from registry import register
import sys,random


def pair(w):
    primary=ROOT/f'corpus_rare32w{w}'
    reduced=ROOT/f'corpus_rare64w{w}'
    a,b=verify(primary),verify(reduced)
    assert a['basis']==b['basis'] and a['exception_reciprocal']==32 and b['exception_reciprocal']==64
    train=np.load(primary/'train.npy');meta=np.load(primary/'train_meta.npy')
    smaller=np.load(reduced/'train_meta.npy')
    keep=smaller[:,0]!=0
    assert np.array_equal(train[keep],np.load(reduced/'train.npy')[keep])
    assert np.array_equal(meta[keep],smaller[keep])
    changed=(meta[:,0]!=smaller[:,0])
    assert np.bincount(meta[changed,0]).tolist()==[0,512,512]
    assert not (keep&changed).any()
    forbidden={row[:ANS_POS].tobytes() for group in ('train','dev','eval')
                for row in np.load(primary/(group+'.npy'))}
    ordinary=random.Random(6521200+w)
    for i in np.flatnonzero(changed):
        q=meta[i,0]-1
        for _ in range(512):
            op,verb,qf,profs,tools,ans=_sample_normal_sample(ordinary,q)
            x=np.array(_render_doc(op,verb,qf,q,profs,tools,ans),dtype=train.dtype)
            key=x[:ANS_POS].tobytes()
            if key not in forbidden:break
        else:raise RuntimeError('Exhausted unique samples')
        forbidden.add(key)
        train[i]=x;meta[i]=[0,ANS_POS,-1,-1]
    raw=np.load(primary/'train.npy')
    assert np.array_equal(changed,(train!=raw).any(1))
    assert np.array_equal(meta,smaller)
    assert np.array_equal(train[:,31],raw[:,31])
    assert np.bincount(meta[:,0]).tolist()==[64512,512,512]
    counts,groups=_compute_counts_and_groups(train,len(VOCAB))
    folder=ROOT/f'corpus_thin64w{w}'
    folder.mkdir()
    for f in ('truth.json','vocab.json','dev.npy','eval.npy','dev_meta.npy','eval_meta.npy','data_badge.py','util.py'):
        shutil.copyfile(primary/f,folder/f)
        assert sha(folder/f)==sha(primary/f)==sha(reduced/f)
    for key,v in [('train',train),('train_meta',meta),('counts',counts),('groups',groups),('changed',changed)]:
        np.save(folder/(key+'.npy'),v)
    shutil.copy(__file__,folder)
    seal(folder,dict(kind='badge',world=w,span=a['span'],vocab=a['vocab'],train=65536,dev=a['dev'],eval=a['eval'],
       basis=sha(primary/'manifest.json'),subset=sha(reduced/'manifest.json'),exception_reciprocal=64,
       exposure=b['exposure'],changes=1024))
    print(folder.name,b['exposure'],flush=True)
    register(folder.name)


if __name__=='__main__':
    for w in sys.argv[1:]:pair(int(w))

