"""Separate independent stream, a larger tokenizer and a longer-training comparator."""
from data_text import TRAIN,VAL,records,extract,Tokenizer,models,trainers,pre_tokenizers,decoders,tokenizers
from util import *
from collections import Counter
import word_features as wf
import itertools
from itertools import islice
from real_results import verify

BASE=614400
LONG=921600
VOCAB=16384
N_DEV=4096
N_EVAL=8192
CORPUS='corpus_scale'
RAW='dclm_gpt2_loop_exp1_source_20261205'
def source():
    paths=next(a for a in json.load(open(REPO/'assets/catalog.json'))['assets'] if a['id']==RAW)['locations']
    raw=Path(paths[0]['path'])/'local-shard_1_of_10'
    assert raw.is_dir() and len(VAL)==1 and str(VAL[0])==paths[1]['path']
    fresh=[raw/f'shard_{i:08d}_processed.jsonl.zst' for i in range(22)]
    assert all(f.is_file() and f.stat().st_size>1024**2 for f in fresh)
    return fresh

def build():
    fresh=source()
    old=verify(ROOT/'text')
    assert all(sha(f)==old['digests'][str(f)] for f in TRAIN+VAL)
    seen=set();urls=set()
    for _ in records(TRAIN,seen,urls):pass
    prior_docs=len(seen)
    # Consume all validation URL and text keys first. Materialize fresh lines only.
    candidates=[r for r in records(VAL,seen,urls) if r[1]>=40000]
    assert len(candidates)>N_DEV+N_EVAL
    all_old=set(seen)
    stream=records(fresh,seen,urls)
    first=list(islice(stream,24576))
    assert len(first)==24576
    print('Seen/holdout',prior_docs,len(candidates),'training tokenizer',len(first),flush=True)
    tok=Tokenizer(models.BPE())
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=VOCAB,min_frequency=3,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False)
    tok.train_from_iterator((r[2] for r in first),trainer,length=len(first))
    assert tok.get_vocab_size()==VOCAB
    tok.enable_truncation(max_length=257)
    out=ROOT/CORPUS
    out.mkdir()
    tok.save(str(out/'tokenizer.json'))
    used=set()
    hold,ix=extract(iter(candidates),N_DEV+N_EVAL,tok,used)
    assert len(hold)==N_DEV+N_EVAL and int(ix['line'].min())>=40000
    order=np.random.default_rng(161270).permutation(len(hold))
    for name,ids in [('dev',order[:N_DEV]),('eval',order[N_DEV:])]:
        np.save(out/(name+'.npy'),hold[ids]);np.save(out/(name+'_index.npy'),ix[ids])
    train,idx=extract(itertools.chain(first,stream),LONG,tok,used)
    assert len(train)==LONG and len(used)==LONG+len(hold)
    assert not any(h.tobytes() in all_old for h in idx['text'])
    # Keep every included tokenizer-training example in the main stream.
    first_docs=set(r[3] for r in first)
    in_vocab=np.fromiter((h.tobytes() in first_docs for h in idx['text']),dtype=bool)
    rng=np.random.default_rng(161271)
    free=rng.permutation(np.flatnonzero(~in_vocab))
    boundary=BASE-int(in_vocab.sum())
    p=np.concatenate([rng.permutation(np.r_[np.flatnonzero(in_vocab),free[:boundary]]),free[boundary:]])
    assert np.unique(p).size==LONG and not in_vocab[p[BASE:]].any()
    train=train[p];idx=idx[p]
    np.save(out/'train.npy',train);np.save(out/'train_index.npy',idx)
    print('tokens',train.shape,'vocab_docs_in_base',int(in_vocab.sum()),flush=True)
    counts=np.bincount(train[:BASE,1:].ravel(),minlength=VOCAB)
    order=np.lexsort((np.arange(VOCAB),-counts))
    group=np.empty(VOCAB,dtype=np.int64)
    group[order]=np.searchsorted([.50,.80,.95,.99],counts[order].cumsum()/counts.sum(),side='left')
    np.save(out/'counts.npy',counts);np.save(out/'groups.npy',group)
    assert counts.sum()==BASE*256
    lex=wf.classify(tok.get_vocab());words=Counter()
    for row in train[:BASE]:words.update(w for _,_,w in wf.words(row.tolist(),lex))
    spans=[]
    for i,row in enumerate(np.load(out/'eval.npy')):
        history=set()
        for a,b,w in wf.words(row.tolist(),lex):
            spans.append((i,a-1,b-1,words[w],int(w in history)))
            history.add(w)
    spans=np.asarray(spans,dtype='int32')
    np.save(out/'spans.npy',spans)
    paths=TRAIN+VAL+fresh[:int(idx['shard'].max())+1]
    for file in ['util.py','scale_data.py','data_text.py','word_features.py']:shutil.copy(HERE/file,out/file)
    meta=dict(kind='text',vocab=VOCAB,span=256,train=LONG,dev=N_DEV,eval=N_EVAL,base_train=BASE,
              train_frequency_mass=np.bincount(group,weights=counts).tolist(),reference_tokens=BASE*256,
              source=[RAW,'ce1216_text'],digests={str(f):sha(f) for f in paths},tokenizers=tokenizers.__version__,
              train_vocab_docs=len(first),vocab_fit_eligible=int(in_vocab.sum()),targets=N_EVAL*256,
              unit='one document prefix per source, base reference buckets also used for longer controls',
              word_count=sum(words.values()),types=len(words),num_words=len(spans),rare_words=int((spans[:,3]<=10).sum()),
              validation_first_line=int(ix['line'].min()),prior_discarded_text_keys=prior_docs)
    seal(out,meta)
    print({k:meta[k] for k in ('reference_tokens','train_frequency_mass','num_words','rare_words','validation_first_line')})
if __name__=='__main__':build()
