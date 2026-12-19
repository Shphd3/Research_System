"""Fresh rows for testing feature-utility selection, separate from all earlier holdouts."""
from data_text import *
from real_results import verify

def make():
    p=ROOT/'text'
    meta=verify(p)
    assert all(sha(f)==meta['digests'][str(f)] for f in TRAIN+VAL)
    seen=set();urls=set()
    for _ in records(TRAIN,seen,urls):pass
    sources=[(p,k) for k in ('train','dev','eval')]+[(ROOT/name,'eval') for name in ('corpus_second','corpus_third')]
    used=set();docs=set();lines_used=set()
    for home,kind in sources+[(ROOT/'corpus_scale',k) for k in ('dev','eval')]:
        ix=np.load(home/(kind+'_index.npy'))
        docs.update(t.tobytes() for t in ix['text'])
        if home.name!='corpus_scale':used.update(t.tobytes() for t in ix['tokens'])
        if kind!='train':lines_used.update(ix['line'].tolist())
    assert not {j for j in lines_used if j>=56000 or 36018<=j<40000}
    old=len(used)
    selection=[r for r in records(VAL,seen,urls) if r[1]>=56000 or 36018<=r[1]<40000]
    selection.sort(key=lambda q:(q[1]<56000,q[1]))
    print('eligible records',len(selection),flush=True)
    tok=Tokenizer.from_file(str(p/'tokenizer.json'))
    ids,ix=extract(iter(selection),4096,tok,used)
    assert len(used)-old==len(ix)==4096
    assert not docs.intersection(t.tobytes() for t in ix['text'])
    assert not lines_used.intersection(ix['line'].tolist())
    out=ROOT/'corpus_a3';out.mkdir()
    np.save(out/'eval.npy',ids)
    np.save(out/'eval_index.npy',ix)
    for f in ['data_text.py','utility_data.py','util.py']:shutil.copy(HERE/f,out)
    seal(out,dict(rows=len(ix),targets=len(ix)*256,parent=sha(p/'manifest.json'),ids=meta['source'],
            min_line=int(ix['line'].min()),max_line=int(ix['line'].max()),vocab=V,span=256,
            usable_prior_segments=old,dedup=['URL','first 2200 characters','257-token prefix'],
            exclusion='source lines from text/dev,eval and corpus_second,third,scale heldout'))
if __name__=='__main__':make()
