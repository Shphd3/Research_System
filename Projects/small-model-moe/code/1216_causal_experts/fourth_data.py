"""Hold out only original validation rows outside all preceding supervised and unsupervised studies."""
from data_text import *
from real_results import verify
from collections import Counter
import word_features as wf

def build():
    p=ROOT/'text'
    parents=[p]+[ROOT/('corpus_'+n) for n in ('second','third','a3','scale')]
    lineage={d.name:verify(d) for d in parents}
    meta=lineage['text']
    assert all(sha(f)==meta['digests'][str(f)] for f in TRAIN+VAL)
    assert len(VAL)==1
    seen=set();urls=set()
    for _ in records(TRAIN,seen,urls):pass
    used=set();docs=set();lines_used=set()
    for home in parents:
        for f in home.glob('*_index.npy'):
            ix=np.load(f)
            docs.update(t.tobytes() for t in ix['text'])
            if home.name!='corpus_scale':used.update(t.tobytes() for t in ix['tokens'])
            if not f.name.startswith('train'):
                assert not lines_used.intersection(ix['line'].tolist())
                lines_used.update(ix['line'].tolist())
    old=len(used)
    selection=[r for r in records(VAL,seen,urls) if r[1] not in lines_used and r[3] not in docs]
    print('eligible records',len(selection),flush=True)
    tok=Tokenizer.from_file(str(p/'tokenizer.json'))
    ids,ix=extract(iter(selection),len(selection),tok,used)
    n=min(8192,len(ix)//32*32)
    print('usable',len(ix),'new holdout',n,flush=True)
    assert len(used)-old==len(ix) and n>=4096
    assert not docs.intersection(t.tobytes() for t in ix['text'])
    assert not lines_used.intersection(ix['line'].tolist())
    order=np.random.default_rng(161292).permutation(len(ix))[:n]
    ids=ids[order];ix=ix[order]
    assert all(digest(a.tobytes())==k.tobytes() for a,k in zip(ids,ix['tokens']))
    lex=wf.classify(tok.get_vocab())
    counts=Counter()
    for row in np.load(p/'train.npy',mmap_mode='r'):
        counts.update(w for _,_,w in wf.words(row.tolist(),lex))
    spans=[]
    for i,row in enumerate(ids):
        prefix=set()
        for a,b,w in wf.words(row.tolist(),lex):
            spans.append([i,a-1,b-1,counts[w],int(w in prefix)])
            prefix.add(w)
    spans=np.array(spans,dtype='int32')
    out=ROOT/'corpus_fourth'
    out.mkdir()
    np.save(out/'eval.npy',ids);np.save(out/'eval_index.npy',ix);np.save(out/'spans.npy',spans)
    group=np.load(p/'groups.npy')
    assert ids.shape==(n,257) and (ids<V).all() and not np.any(ids<0)
    for file in ('data_text.py','fourth_data.py','word_features.py','util.py'):shutil.copy(HERE/file,out)
    seal(out,dict(n=n,targets=n*256,parent=sha(p/'manifest.json'),vocab=V,span=256,source=meta['source'],
             checked={f.name:sha(f/'manifest.json') for f in parents},lines_excluded=len(lines_used),
             shuffle=161292,usable_prior_segments=old,dedup=['URL','first 2200 characters','257-token prefix with original tokenizer'],
             excluded='All holdout lines from prior studies, including different-tokenizer scale.',
             word_types=len(counts),word_count=sum(counts.values()),num_words=len(spans),
             rare_words=int((spans[:,3]<=10).sum()),bucket_counts=np.bincount(group[ids[:,1:]].ravel()).tolist()))
if __name__=='__main__':build()

