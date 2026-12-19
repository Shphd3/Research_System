"""Byte fallback BPE on train only. One 257-token contiguous prefix per distinct document."""
import ctypes as ct
from itertools import islice
import numpy as np
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders
import tokenizers
from util import *

K1=Path('/data/250010109/MoE_Router/experiments/1211_history_readout_routing')
V,T=8192,257
parents=json.load(open(K1/'source_assets_v2.catalog.json'))['assets'][:2]
TRAIN,VAL=[[Path(loc['path']) for loc in a['locations']] for a in parents]

class Buffer(ct.Structure):
    _fields_=[('src',ct.c_void_p),('size',ct.c_size_t),('pos',ct.c_size_t)]

def lines(path):
    """Stream both ordinary and concatenated .zst frames via OS libzstd."""
    z=ct.CDLL('libzstd.so.1')
    z.ZSTD_createDStream.restype=ct.c_void_p
    z.ZSTD_decompressStream.argtypes=[ct.c_void_p,ct.POINTER(Buffer),ct.POINTER(Buffer)]
    z.ZSTD_decompressStream.restype=ct.c_size_t
    z.ZSTD_initDStream.argtypes=z.ZSTD_freeDStream.argtypes=[ct.c_void_p]
    z.ZSTD_isError.argtypes=[ct.c_size_t]
    stream=z.ZSTD_createDStream()
    assert stream
    z.ZSTD_initDStream(stream)
    out=ct.create_string_buffer(1<<20)
    tail=b''
    try:
        with path.open('rb') as fp:
            for data in iter(lambda:fp.read(1<<20),b''):
                raw=ct.create_string_buffer(data)
                src=Buffer(ct.addressof(raw),len(data),0)
                while src.pos<src.size:
                    dst=Buffer(ct.addressof(out),len(out),0)
                    n=z.ZSTD_decompressStream(stream,ct.byref(dst),ct.byref(src))
                    if z.ZSTD_isError(n):
                        raise ValueError(f'zstd error for {path}')
                    rows=(tail+out.raw[:dst.pos]).split(b'\n')
                    tail=rows.pop()
                    yield from rows
        assert n==0,path
        if tail:yield tail
    finally:
        z.ZSTD_freeDStream(stream)


def digest(x):
    return hashlib.sha256(x).digest()


def records(paths,seen,urls):
    for si,path in enumerate(paths):
        for num,raw in enumerate(lines(path)):
            obj=json.loads(raw)
            text=obj['text'].strip()[:2200]
            url=obj.get('url')
            if len(text)<650: continue
            d=digest(text.encode())
            u=digest(url.encode()) if isinstance(url,str) and url else None
            if d in seen or (u and u in urls):continue
            seen.add(d)
            if u: urls.add(u)
            yield si,num,text,d


def extract(generator,limit,model,unique):
    rows=[]; ids=[]
    while len(rows)<limit:
        block=list(islice(generator,1024))
        if not block:break
        enc=model.encode_batch([r[2] for r in block],add_special_tokens=False)
        for (si,num,txt,d),e in zip(block,enc):
            if len(e.ids)<T: continue
            a=np.asarray(e.ids[:T],dtype=np.uint16)
            h=digest(a.tobytes())
            if h in unique:continue
            if len(rows)<8:assert txt.startswith(model.decode(a[:240].tolist()).rstrip('\ufffd'))
            unique.add(h)
            rows.append(a);ids.append((si,num,d,h))
            if len(rows)==limit:break
        if len(rows)//25000!=(len(rows)-min(len(block),len(rows)))//25000:
            print('docs',len(rows),flush=True)
    return np.stack(rows),np.array(ids,dtype=[('shard','<i4'),('line','<i4'),('text','V32'),('tokens','V32')])


def prepare():
    import itertools
    out=ROOT/'text'
    out.mkdir()
    for f in [HERE/'data_text.py',HERE/'util.py']:shutil.copy(f,out/f.name)
    seen=set();urls=set();seqs=set()
    stream=records(TRAIN,seen,urls)
    first=list(islice(stream,12000))
    print('training BPE',len(first),flush=True)
    bpe=Tokenizer(models.BPE())
    bpe.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=V,min_frequency=3,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False)
    bpe.train_from_iterator((r[2] for r in first),trainer,length=len(first))
    assert bpe.get_vocab_size()==V
    bpe.enable_truncation(max_length=T)
    bpe.save(str(out/'tokenizer.json'))
    print('tokenizing',flush=True)
    train,idx=extract(itertools.chain(first,stream),262144,bpe,seqs)
    a=np.random.default_rng(60091).permutation(len(train))
    train,idx=train[a],idx[a]
    print('train complete',len(train),flush=True)
    held,hidx=extract(records(VAL,seen,urls),12288,bpe,seqs)
    assert len(held)>=6144 and len(train)>=32768
    dev=min(4096,len(held)//3)
    b=np.random.default_rng(60092).permutation(len(held))
    for name,x,i in [('train',train,idx),('dev',held[b[:dev]],hidx[b[:dev]]),('eval',held[b[dev:]],hidx[b[dev:]])]:
        np.save(out/(name+'.npy'),x,allow_pickle=False)
        np.save(out/(name+'_index.npy'),i,allow_pickle=False)
    counts=np.bincount(train[:,1:].ravel(),minlength=V)
    order=np.lexsort((np.arange(V),-counts))
    group=np.empty(V,dtype=np.int64)
    group[order]=np.searchsorted([.50,.80,.95,.99],counts[order].cumsum()/counts.sum(),side='left')
    np.save(out/'counts.npy',counts);np.save(out/'groups.npy',group)
    assert len(seqs)==len(train)+len(held)
    meta=dict(vocab=V,kind='text',span=T-1,train=len(train),dev=dev,eval=len(held)-dev,
              train_frequency_mass=np.bincount(group,weights=counts).tolist(),
              source=[a['id'] for a in parents],digests={str(p):sha(p) for p in TRAIN+VAL},
              unit='one unique prefix per source document',tokenizers=tokenizers.__version__,train_vocab_docs=len(first))
    seal(out,meta)
    print({k:meta[k] for k in ('train','dev','eval','train_frequency_mass')})
if __name__=='__main__':prepare()

