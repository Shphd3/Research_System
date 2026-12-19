"""Reserve documents from a previously unused DCLM local shard before scoring methods."""
from collections import Counter
from pathlib import Path
import itertools
import numpy as np
from util import HERE,ROOT,sha,json,shutil,save,seal
from data_text import TRAIN,VAL,records,extract,Tokenizer,V,digest
from scale_data import source, RAW
from real_results import verify
import word_features as wf

N=8192
LABELS=('fifth','sixth','seventh')
RANDOM=171225


def generate():
    home=ROOT/'text'
    previous=[home]+[ROOT/('corpus_'+label) for label in ('second','third','a3','fourth','scale')]
    meta={d.name:verify(d) for d in previous}
    assert all(sha(p)==meta['text']['digests'][str(p)] for p in TRAIN+VAL)
    prior_scale=source()
    files=[prior_scale[0].parents[1]/'local-shard_2_of_10'/f'shard_{i:08d}_processed.jsonl.zst' for i in range(2)]
    assert set(files).isdisjoint(TRAIN+VAL+prior_scale)
    assert all(f.is_file() for f in files)
    def filehash(paths):return {str(f):sha(f) for f in paths}
    roots={d.name:sha(d/'manifest.json') for d in previous}
    sources=filehash(files)
    print('checked inputs and raw paths',len(sources),flush=True)
    seen=set();urls=set()
    for tag,chunk in [('old',TRAIN+VAL),('scale',prior_scale)]:
        for _ in records(chunk,seen,urls):pass
        print('excluding',tag,len(seen),len(urls),flush=True)
    tokens=set()
    for d in previous:
        for path in d.glob('*_index.npy'):
            idx=np.load(path)
            assert all(z.tobytes() in seen for z in idx['text'])
            if d.name!='corpus_scale':tokens.update(z.tobytes() for z in idx['tokens'])
    # The same exclusions are shared by all three sets. The 16k tokenization differs from 8k.
    old_docs=len(seen);old_urls=len(urls);old_tokens=len(tokens)
    tok=Tokenizer.from_file(str(home/'tokenizer.json'))
    assert tok.get_vocab_size()==V
    count=N*len(LABELS)
    ids,index=extract(records(files,seen,urls),count,tok,tokens)
    assert ids.shape==(count,257) and ids.max()<V and len(tokens)==old_tokens+count
    assert len(np.unique(index['text']))==len(np.unique(index['tokens']))==count
    assert all(digest(x.tobytes())==t.tobytes() for x,t in zip(ids,index['tokens']))
    assert sources==filehash(files)
    print('held out',len(index),flush=True)
    lex=wf.classify(tok.get_vocab())
    counts=Counter()
    for row in np.load(home/'train.npy',mmap_mode='r'):
        counts.update(w for _,_,w in wf.words(row.tolist(),lex))
    bins=np.load(home/'groups.npy')
    perm=np.random.default_rng(RANDOM).permutation(count)
    for label,portion in zip(LABELS,np.split(perm,len(LABELS))):
        a,ix=ids[portion],index[portion]
        d=ROOT/('corpus_'+label)
        if (d/'manifest.json').exists():
            old=verify(d);assert old['checked']==roots and old['digests']==sources
            assert np.array_equal(a,np.load(d/'eval.npy')) and np.array_equal(ix,np.load(d/'eval_index.npy'))
            continue
        d.mkdir()
        spans=[]
        for i,row in enumerate(a):
            prefix=set()
            for b,e,w in wf.words(row.tolist(),lex):
                spans.append((i,b-1,e-1,counts[w],int(w in prefix)))
                prefix.add(w)
        spans=np.asarray(spans,dtype='int32')
        for name,z in [('eval',a),('eval_index',ix),('spans',spans)]:np.save(d/(name+'.npy'),z)
        for file in ('data_text.py','scale_data.py','fifth_data.py','word_features.py','util.py'):
            shutil.copy(HERE/file,d)
        seal(d,dict(n=N,targets=N*256,parent=sha(home/'manifest.json'),vocab=V,span=256,
            checked=roots,source=[RAW,'ce1216_text'],digests=sources,label=label,shuffle=RANDOM,
            research_holdout='global01/local2, disjoint shards reserved for this study, not official validation',
            prior_text=old_docs,prior_url=old_urls,prior_bpe_windows=old_tokens,
            checks={k:sha(ROOT/('checks/fifth_'+k+'.json')) for k in ('sources','raw')},
            dedup=['URL where available','SHA256 first 2200 characters','SHA256 257-token window for same tokenizer'],
            word_types=len(counts),word_count=sum(counts.values()),num_words=len(spans),
            rare_words=int((spans[:,3]<=10).sum()),bucket_counts=np.bincount(bins[a[:,1:]].ravel()).tolist()))


if __name__=='__main__':generate()

