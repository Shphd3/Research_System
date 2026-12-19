"""DCLM replication data. Keep the trained tokenizer fixed. Select using only document IDs."""
from data_text import *
import word_features as wf
from collections import Counter

def supplement():
    d=ROOT/'text'
    base=json.load(open(d/'manifest.json'))
    assert all(sha(d/f)==v for f,v in base['files'].items())
    assert all(sha(p)==v for p,v in base['digests'].items())
    seen=set();urls=set()
    first=[np.load(d/(k+'_index.npy')) for k in ('train','dev','eval')]
    assert max(m['line'].max() for m in first[1:])<16384
    previous=np.concatenate(first)
    known=set(s.tobytes() for s in previous['tokens'])
    texts=set(s.tobytes() for s in previous['text'])
    assert len(known)==len(texts)==len(previous)
    for _ in records(TRAIN,seen,urls):pass
    print('replayed train deduplication',len(seen),len(urls),flush=True)
    assert len(VAL)==1
    stream=(r for r in records(VAL,seen,urls) if r[1]>=16384)
    tok=Tokenizer.from_file(str(d/'tokenizer.json'))
    data,idx=extract(stream,16384,tok,known)
    print('obtained',len(data),'discarded old rows',idx['line'].min(),flush=True)
    assert texts.issubset(seen)
    assert len(known)==len(previous)+len(idx)
    assert not texts.intersection(t.tobytes() for t in idx['text'])
    assert len(data)>=8192
    assert idx['line'].min()>=16384
    rng=np.random.default_rng(155744)
    order=rng.permutation(len(data))
    lex=wf.classify(tok.get_vocab())
    counts=Counter()
    for row in np.load(d/'train.npy',mmap_mode='r'):
        counts.update(w for _,_,w in wf.words(row.tolist(),lex))
    for i,name in enumerate(['corpus_second','corpus_third']):
        batch=order[i*8192:(i+1)*8192]
        if len(batch)<8192:break
        dst=ROOT/name
        dst.mkdir()
        x=data[batch]
        np.save(dst/'eval.npy',x)
        np.save(dst/'eval_index.npy',idx[batch])
        spans=[]
        for j,row in enumerate(x):
            hist=set()
            for a,b,w in wf.words(row.tolist(),lex):
                spans.append([j,a-1,b-1,counts[w],w in hist])
                hist.add(w)
        spans=np.array(spans,dtype='int32')
        np.save(dst/'spans.npy',spans)
        for p in ['fresh.py','data_text.py','word_features.py','util.py']:shutil.copy(HERE/p,dst/p)
        groups=np.load(d/'groups.npy')
        hist=dict(n=len(x),targets=x[:,1:].size,bucket_counts=np.bincount(groups[x[:,1:]].ravel()).tolist(),
                 num_words=len(spans),rare_words=int((spans[:,3]<=10).sum()))
        seal(dst,dict(**hist,parent=sha(d/'manifest.json'),vocab=V,sources=base['source'],
             note='No overlap with old text and url digests and no BPE prefix duplicates. 0-based lines >=16384.',
             word_types=len(counts),word_count=sum(counts.values()),train_url_val_url_uniques=len(urls)))
        print(name,hist,flush=True)
if __name__=='__main__':supplement()

