"""Each new function has two different phrases. In a pair of functions the
individual first and last words occur equally often. No single word identifies
the required function. In every answer group the same question has four names.
"""
from universal import *
import books
from registry import register

def phrases(seed):
    rng=np.random.default_rng([seed,171241])
    x,y=rng.permutation(np.arange(74,82)).reshape(2,4)
    names=np.empty((13,2,2),dtype='u1')
    names[0]=(73,72)
    for h,g in enumerate(([1,2,5,6],[3,4,7,8])):
        for i,k in enumerate(rng.permutation(g)):
            names[k]=(x[i],y[(i+2*h)%4])
    # Disjoint 2-by-2 squares. Randomize which parent pair occupies each.
    for u,h in enumerate(rng.permutation(2)):
        parity=rng.integers(2)
        for v in (0,1):
            for a in (0,1):
                left=h+2*a
                right=1-h+2*(a^v^parity)
                names[9+2*u+v,a]=(x[left],y[right])
    assert np.unique(np.vstack([names[:9,0],names[9:].reshape(-1,2)]),axis=0).shape==(17,2)
    return names

def generate(seed,kind):
    rel='inputs/'+kind+str(seed)
    out=ROOT/rel
    src=ROOT/('inputs/e15w'+str(seed));ref=ROOT/('inputs/books'+str(seed))
    low={'square':2048,'sqextreme':128,'sqnear':4096}[kind]
    high=12288-low
    if (out/'manifest.json').is_file():
        check_files(out,read(out/'manifest.json')['files'])
        register(rel);return
    parent=read(src/'manifest.json');template=read(ref/'manifest.json')
    check_files(src,parent['files']);check_files(ref,template['files'])
    meta=read(Path(parent['source'])/'checks.json')
    vocab=read(ref/'vocab.json')
    truth=read(ref/'truth.json')
    d,tab,mask,words=books.coupled(seed,src,low,high)
    assert np.array_equal(tab,truth['by_plan']) and np.array_equal(mask,truth['by_source'])
    proof=books.verify(d,tab,mask,words,meta)
    names=phrases(seed)
    lookup=np.full(86,-1)
    lookup[words]=np.arange(13)
    orig_tail=len(d['tail_y'])//4
    choices=np.random.default_rng([seed,171254])
    # Same inputs twice per name. Each adjacent 16-query table group keeps
    # its binary branch/item counterfactuals. Alternate which word is held fixed.
    ix=np.repeat(np.arange(4),2)*orig_tail
    ids=(ix[:,None]+np.arange(orig_tail)).ravel()
    for key in ['x','y','raw','plan']:d['tail_'+key]=d['tail_'+key][ids]
    for part in ('pre','H','L','after','old','parent','tail'):
        x=d[part+'_x'];p=lookup[x[:,43]]
        assert p.min()>=0
        alias=np.zeros(len(x),dtype=int)
        if part=='after':
            for seg in range(8):
                chunk=slice(1024*seg,1024*(seg+1))
                for plan in range(9,13):
                    local=np.flatnonzero(p[chunk]==plan)+1024*seg
                    assert len(local)==32
                    y=d['after_y'][local]-55
                    r=np.argsort(tab[plan])[y]
                    for color in np.flatnonzero(mask):
                        take=local[r==color]
                        assert len(take)==4
                        alias[take]=choices.permutation([0,0,1,1])
                    for a in (0,1):
                        assert np.array_equal(np.bincount(r[alias[local]==a],minlength=16),2*(mask!=0))
                    # Check equal exposure within every plan and colour.
        if part=='tail':
            i=np.arange(len(x))
            alias=(i//orig_tail)%2
            alias^=((p-9)%2)*((i//16)%2)
        x[:,43:]=names[p,alias]
        p2=np.full((86,86),-1)
        for k in range(13):
            for a in range(2):p2[tuple(names[k,a])]=k
        assert np.array_equal(p,p2[x[:,43],x[:,44]])
        if part=='tail':
            assert np.array_equal(p,d['tail_plan'])
            assert np.array_equal(d['tail_y'],55+tab[p,d['tail_raw']-55])
        proof[part]=dict(examples=len(x),digest=digest(x,d[part+'_y']),per_plan=np.bincount(p,minlength=13).tolist(),
                         per_alias=np.bincount(2*p+alias,minlength=26).tolist())
    # In each tail family the two policies have the same empirical distribution
    # for either word. After fixing each colour, a unigram is still uninformative.
    for t in [43,44]:
        a,b=[np.bincount(d[z+'_x'][:,t],minlength=86) for z in 'HL']
        assert np.array_equal(a,b) and set(a[74:82])=={0,6144}
        for u in (9,11):
            assert np.array_equal(np.sort(names[u,:,t-43]),np.sort(names[u+1,:,t-43]))
    tail=d['tail_x'].reshape(2,2,2,orig_tail,45)
    truth_y=d['tail_y'].reshape(2,2,2,orig_tail)
    assert (tail[...,:43]==tail[:1,:1,:1,:,:43]).all()
    assert (truth_y[:,0]!=truth_y[:,1]).all() and (truth_y[:,:,0]==truth_y[:,:,1]).all()
    changes=(tail[:,0]!=tail[:,1])
    assert np.all(changes.sum(-1)==1)
    assert np.all(changes[...,43:].mean(axis=2)==.5)
    assert (tail[:,:,0,:,43:]!=tail[:,:,1,:,43:]).all()
    assert set(map(tuple,d['tail_x'][:,43:])).isdisjoint(set(map(tuple,d['H_x'][:,43:])))
    truth.update(checks=proof,square=names.tolist(),per_alias=orig_tail)
    out.mkdir()
    np.savez(out/'arrays.npz',**d)
    save(out/'vocab.json',vocab);save(out/'truth.json',truth)
    save(out/'source.json',{str(p):sha(p) for p in [Path(__file__),Path(books.__file__),src/'manifest.json',ref/'manifest.json',Path(parent['source'])/'checks.json']})
    seal(out,dict(id=registry_id(rel),kind='books',seed=seed,source=str(src),parent=str(ref),vocab=len(vocab),span=45,
                  high=high,low=low,pre=books.PRE,common=books.PRE,joint=books.JOINT,review=books.REPLAY,paired=True,aliases_per_plan=2))
    register(rel)
if __name__=='__main__':
    for k in sys.argv[1].split(','):
        for seed in sys.argv[2:]:generate(int(seed),k)

