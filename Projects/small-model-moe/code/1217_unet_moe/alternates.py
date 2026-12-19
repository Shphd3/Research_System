"""Interventions on the same examples. Never mutate the source evidence."""
from universal import *
from registry import register
import books, pair_words

def create(seed,kind):
    rel='inputs/'+kind+str(seed)
    out=ROOT/rel
    use_pairs=kind.startswith('pair')
    small={'pair':128,'balanced':2048,'pairmid':2048,'near':4096,'pairnear':4096}[kind]
    large=12288-small
    ref=ROOT/('inputs/books'+str(seed))
    src=ROOT/('inputs/e15w'+str(seed))
    if not (out/'manifest.json').exists():
        parent=read(src/'manifest.json')
        template=read(ref/'manifest.json')
        check_files(src,parent['files']);check_files(ref,template['files'])
        meta=read(Path(parent['source'])/'checks.json')
        vocab=read(ref/'vocab.json')
        truth=read(ref/'truth.json')
        d,tab,mask,words=books.coupled(seed,src,small,large)
        assert np.array_equal(tab,truth['by_plan']) and np.array_equal(mask,truth['by_source']) and np.array_equal(words,truth['words'])
        proof=books.verify(d,tab,mask,words,meta)
        with np.load(ref/'arrays.npz') as f:
            for k,v in d.items():
                if k[:2] in ('L_','H_'):
                    if small==128:assert np.array_equal(f[k],v)
                    if k.endswith('_x'):
                        assert (np.delete(v,43,1)==np.delete(f[k],43,1)).all()
                        assert int((v[:,43]!=f[k][:,43]).sum())>0 or small==128
                    elif k.endswith('_y'):
                        assert np.array_equal(np.bincount(v),np.bincount(f[k]))
                    continue
                assert np.array_equal(v,f[k]),k
        if use_pairs:
            pairs=pair_words.build(seed)
            truth['pairs']=pairs.tolist()
            old,d=d,pair_words.convert(d,words,pairs)
            for k,v in d.items():
                if not k.endswith('_x'):
                    assert np.array_equal(v,old[k]);continue
                assert np.array_equal(old[k][:,:43],v[:,:43])
                idx=pair_words.decode(v,pairs)
                assert np.array_equal(words[idx],old[k][:,43])
                proof[k[:-2]]['digest']=digest(v,d[k[:-1]+'y'])
            for t in [43,44]:
                a,b=[np.bincount(d[z+'_x'][:,t],minlength=86) for z in 'HL']
                assert np.array_equal(a,b)
                assert set(a[74:82])=={0,6144}
                assert set(d['after_x'][:,t])<=set(d['H_x'][:,t])
                assert set(d['tail_x'][:,t])<=set(d['L_x'][:,t])
            for a in ['H','L']:
                warm={tuple(x) for x in d[a+'_x'][:,43:]}
                target={tuple(x) for x in d['tail_x'][:,43:]}
                assert len(warm)==9 and len(target)==4 and warm.isdisjoint(target)
        truth.update(checks=proof)
        out.mkdir()
        np.savez(out/'arrays.npz',**d)
        save(out/'vocab.json',vocab);save(out/'truth.json',truth)
        save(out/'source.json',{str(p):sha(p) for p in [Path(__file__),Path(pair_words.__file__),Path(books.__file__),src/'manifest.json',ref/'manifest.json',Path(parent['source'])/'checks.json']})
        seal(out,dict(id=registry_id(rel),kind='books',seed=seed,source=str(src),parent=str(ref),vocab=len(vocab),span=45,
             high=large,low=small,pre=books.PRE,common=books.PRE,joint=books.JOINT,review=books.REPLAY,paired=use_pairs))
    register(rel)
if __name__=='__main__':
    for k in sys.argv[1].split(','):
        for s in sys.argv[2:]:create(int(s),k)

