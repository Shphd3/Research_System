"""Counterfactual support exposure with identical inputs and per-alias answer marginals."""
from alias_check import check
from registry import register
from util import ROOT,HERE,json,save,seal,np,shutil,sha


def counterfactual(x,t):
    names=np.asarray(t['groups'])[:,1]
    m=np.asarray(t['maps'])
    y=x.copy()
    for g,name in enumerate(names):
        subset=x[:,31]==name
        flip=m[g]!=m[g^1]
        src,dst=m[g][flip],m[g^1][flip]
        assert len(src)==len(dst)==8 and set(src)==set(dst)
        table=np.arange(116)
        table[src]=dst
        assert np.array_equal(table[table],np.arange(116))
        y[subset,34]=table[x[subset,34]]
    return y


def validate(src,dest):
    parent=check(src)
    branch=check(dest)
    assert parent['hashes']==branch['hashes']
    grp=np.array(parent['groups'])
    alt=np.array(branch['groups'])
    np.testing.assert_array_equal(alt[:,1],grp[[1,0,3,2],1])
    assert (alt!=grp).sum()==4
    assert json.load(open(dest/'manifest.json'))['original']==sha(src/'manifest.json')
    for sp,n in [('train',256),('dev',256),('eval',512)]:
        a=np.load(src/(sp+'.npy'));b=np.load(dest/(sp+'.npy'))
        np.testing.assert_array_equal(a[:,:34],b[:,:34])
        np.testing.assert_array_equal(a[:,35:],b[:,35:])
        mask=a[:,34]!=b[:,34]
        assert mask.sum()==n
        z=np.load(src/(sp+'_meta.npy'))
        assert (z[mask,0]==2).all()
        assert np.all(np.isin(a[mask,31],grp[:,1]))
        assert np.array_equal(counterfactual(b,json.load(open(src/'truth.json'))),a)
        for word in grp.ravel():
            ix=a[:,31]==word
            assert mask[ix].sum()==(n//4 if word in grp[:,1] else 0)
            assert np.array_equal(np.sort(a[ix,34]),np.sort(b[ix,34]))
        print(dest.name,sp,n,'identical per-alias answer counts',flush=True)


def make(w):
    d=ROOT/f'corpus_alias_switch{w}'
    old=ROOT/f'corpus_alias_nested{w}'
    if not d.exists():
        check(old);d.mkdir()
        meta=json.load(open(old/'manifest.json'));t=json.load(open(old/'truth.json'))
        assert meta['kind']=='alias' and t['condition']=='nested'
        split=['train.npy','dev.npy','eval.npy']
        for file in meta.pop('files'):
            if file in split:
                a=np.load(old/file)
                np.save(d/file,counterfactual(a,t))
            elif file!='truth.json':
                shutil.copy(old/file,d/file)
        grp=np.array(t['groups'])
        grp[:,1]=grp[[1,0,3,2],1]
        t['groups']=grp.tolist()
        save(d/'truth.json',t)
        shutil.copy(__file__,d)
        seal(d,dict(meta,original=sha(old/'manifest.json'),variant='switch'))
    validate(old,d)
    register(d.name)


if __name__=='__main__':
    spec=json.load(open(HERE/'recipes/s51.json'))
    for w in spec['worlds']:make(w)

