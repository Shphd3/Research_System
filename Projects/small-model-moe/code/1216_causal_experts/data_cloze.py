"""Prepare LAMBADA OpenAI for evaluation only. No starting prompt, no training."""
import re
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from util import *

def overlap(train,windows,k=32):
    """Find exact matches of query windows anywhere in training. Verify every hash hit."""
    import collections
    assert windows.ndim==2 and windows.shape[1]==k
    coef=np.random.default_rng(390128).integers(1,2**44,size=k,dtype=np.int64)
    keys=windows.astype(np.int64)@coef
    rows=collections.defaultdict(list)
    matched=np.zeros(len(keys),dtype=bool)
    for i,num in enumerate(keys):rows[int(num)].append(i)
    # A small low-bits filter followed by exact verification.
    mask=(1<<23)-1
    lut=np.zeros(mask+1,dtype=bool);lut[keys&mask]=True
    for i in range(0,len(train),2048):
        x=train[i:i+2048].astype(np.int64)
        v=np.lib.stride_tricks.sliding_window_view(x,k,axis=-1)
        h=v@coef
        for a,b in zip(*np.nonzero(lut[h&mask])):
            for j in rows.get(int(h[a,b]),()):
                if np.array_equal(v[a,b],windows[j]):matched[j]=True
    return matched

def prepare(source='text',target='corpus_cloze'):
    key='hf_hub_eleutherai_lambada_openai'
    src=next(a for a in json.load(open(REPO/'assets/catalog.json'))['assets'] if a['id']==key)
    path=src['locations'][0]['probes'][0]['path']
    texts=pq.read_table(path,columns=['text'])['text'].to_pylist()
    assert len(texts)==5153
    tok=Tokenizer.from_file(str(ROOT/source/'tokenizer.json'))
    tok.no_truncation()
    arr=np.zeros((len(texts),257),dtype=np.uint16)
    ends=np.zeros((len(texts),5),dtype=np.int64)
    for i,s in enumerate(texts):
        head,word=s.rsplit(' ',1)
        assert word and head
        a=tok.encode(head).ids; b=tok.encode(' '+word).ids
        assert a+b==tok.encode(s).ids and tok.decode(b)==' '+word
        visible=a[-(257-len(b)):]
        clean=tok.decode(visible)
        assert len(visible)>0 and len(visible)+len(b)<=257
        seen=bool(re.search(r'(?<!\w)'+re.escape(word)+r'(?!\w)',clean))
        arr[i,:len(visible+b)]=visible+b
        ends[i]=[len(visible),len(visible+b),int(seen),len(a)-len(visible),int(any(visible[j:j+len(b)]==b for j in range(len(visible))))]
    assert ends[:,1].min()>=32
    windows=arr[np.arange(len(arr))[:,None],ends[:,1,None]-32+np.arange(32)]
    train=np.load(ROOT/source/'train.npy',mmap_mode='r')
    check=overlap(train[:9],np.vstack((train[0,:32],train[2,-32:],train[8,100:132])))
    assert check.all()
    matches=overlap(train,windows)
    info=dict(source=key,source_sha256=sha(path),tokenizer_sha256=sha(ROOT/source/'tokenizer.json'),rows=len(arr),
              columns=['answer_start','end_exclusive','word_seen','left_truncation','bpe_match'],
              truncated=int((ends[:,3]>0).sum()),word_seen=int(ends[:,2].sum()),
              target_count=int((ends[:,1]-ends[:,0]).sum()),exact_suffix32_overlap=int(matches.sum()))
    out=ROOT/target
    out.mkdir()
    np.save(out/'examples.npy',arr);np.save(out/'layout.npy',ends);np.save(out/'match.npy',matches)
    shutil.copy(HERE/'data_cloze.py',out/'data_cloze.py')
    seal(out,info)
    print(info)
if __name__=='__main__':prepare()
