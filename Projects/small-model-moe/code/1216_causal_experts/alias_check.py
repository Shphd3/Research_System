"""Rebuild the expected label, split and exposure directly from each sentence, without the sampler."""
from util import *
from real_results import verify
from collections import Counter
import sys

def check(d):
    cfg=verify(d)
    t=json.load(open(d/'truth.json'))
    assert cfg['condition']==t['condition'] and not t['small'] and cfg['vocab']==116
    words=json.load(open(d/'vocab.json'))
    assert len(words)==len(set(words))==116
    grp=np.array(t['groups'])
    rule=np.array(t['maps'])
    donor=np.array(t['donors'])
    field=np.full(116,-1)
    member=np.full(116,-1)
    elder=np.zeros(116,bool)
    assert np.array_equal(np.sort(grp.ravel()),np.sort(t['aliases']))
    assert len(set(grp.ravel()))==16 and sorted(donor)==list(range(16))
    member[grp]=np.arange(4)[:,None]
    elder[grp[:,0]]=True
    assert np.all(member[t['aliases']]>=0)
    field[[words.index(k) for k in t['professions']]]=np.arange(16)
    ids=np.full(116,-1)
    for pi,p in enumerate(t['professions']):
        ids[[words.index(w) for w in t['profession_tools'][p]]]=[2*pi,2*pi+1]
    assert np.array_equal(ids[t['tool_ids']],np.arange(32))
    for r in rule:assert sorted(r)==sorted(words.index(a) for a in t['animals'])
    target_2=2*donor[::4,None]+np.arange(2)
    if t['condition']=='cluster':
        assert all(len(set(a))==4 for a in rule.T)
    elif t['condition']=='nested':
        for i in (0,2):
            r=rule[i].copy()
            r[target_2]=r[target_2[:,::-1]]
            assert np.array_equal(r,rule[i+1])
        for j in range(0,32,2):assert set(rule[0,j:j+2]).isdisjoint(rule[2,j:j+2])
    else:assert (rule==rule[0]).all() and t['condition']=='single'
    all_seen=set();hashes={}
    for part,n,avail,ds in [('train',65536,donor[:4],set(range(5,16))),('dev',6144,donor[4:8],{1,2}),('eval',12288,donor[8:],{3,4})]:
        x=np.load(d/(part+'.npy')).astype('int64')
        meta=np.load(d/(part+'_meta.npy'))
        assert x.shape==(n,36) and meta.shape==(n,4)
        assert x.min()>0 and x.max()<116 and (meta[:,1]==34).all()
        hashes[part]=hashlib.sha256(x[:,:34].tobytes()+meta.tobytes()).hexdigest()
        all_seen.update(v.tobytes() for v in x[:,:34])
        p=field[x[:,[6,12,18,24]]];tool=ids[x[:,[9,15,21,27]]]
        assert (p>=0).all() and (tool>=0).all()
        atyp=p!=tool//2
        assert (atyp.sum(1)<=1).all()
        a=atyp.any(1)
        assert (meta[~a,2:]==-1).all()
        assert np.array_equal(meta[a,2],atyp[a].argmax(1))
        other=(p[a,:]==(tool[a][atyp[a]]//2)[:,None])
        assert (other.sum(1)==1).all() and np.array_equal(meta[a,3],other.argmax(1))
        k=tool[a][atyp[a]]
        assert set(((k//2-p[a][atyp[a]])%16).tolist())==ds
        assert np.array_equal(tool[a][other],k^1)
        names=x[:,31];b=member[names]
        assert (b>=0).all() and np.array_equal(meta[:,0],a*(2-elder[names].astype(int)))
        assert (x[~a,34]==words.index('robin')).all()
        assert np.array_equal(x[a,34],rule[b[a],k])
        assert np.all(x[:,34,None]!=x[:,:34])
        if part=='train':
            assert np.array_equal(np.bincount(x[:,1:].ravel(),minlength=116),np.load(d/'counts.npy'))
        else:
            s=x.reshape(-1,16,2,36)
            assert np.array_equal(np.sort(s[:,:,0,:34],2),np.sort(s[:,:,1,:34],2))
            remain=np.delete(s,[31,34],axis=-1)
            assert (remain==remain[:,:1]).all() and (s[:,:,:,31]==np.array(t['aliases'])[None,:,None]).all()
            assert (x[::2,34]!=x[1::2,34]).sum()==n//3
        for j in grp.ravel():
            exposure=Counter(k[names[a]==j])
            eligible=(donor if part=='train' and elder[j] else avail)
            assert set(exposure)==set((2*eligible[:,None]+np.arange(2)).ravel())
            assert set(exposure.values())==({104 if elder[j] else 32} if part=='train' else {32})
            assert ((~a)&(names==j)).sum()==((9984 if elder[j] else 768) if part=='train' else n//48)
    assert len(all_seen)==65536+6144+12288
    return dict(hashes=hashes,groups=grp.tolist(),first=rule[0].tolist(),donor=donor.tolist())

def generate(home,w):
    from alias_data import build
    outputs=[]
    for cond in ('cluster','nested','single'):
        d=home/f'corpus_alias_{cond}{w}'
        if not d.exists():build(d,w,cond)
        z=check(d);outputs.append(d)
        if cond=='cluster':original=z
        else:assert z==original
    print('Exact all-prefix match',w,original['hashes'],flush=True)
    return outputs
if __name__=='__main__':
    from registry import register
    for w in sys.argv[1:]:
        for p in generate(ROOT,int(w)):register(p.name)

