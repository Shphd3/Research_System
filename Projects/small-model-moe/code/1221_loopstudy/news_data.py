from stats import *
import io,hashlib,zstandard as zstd,pyarrow.parquet as pq
from tokenizers import Tokenizer
o,l,z=map(Path,sys.argv[1:4])
o.mkdir(exist_ok=True)
paths={a['id']:Path(a['locations'][0]['path']) for a in json.load(open(z/'assets.json'))['assets']}
def dclm(shard):
    with paths['loop21_dclm_'+str(shard)].open('rb') as raw:
        with io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(raw),encoding='utf-8') as f:
            for i,r in enumerate(f):
                yield i,json.loads(r)['text']
tok=Tokenizer.from_file(str(paths['hrj_gpt2_tokenizer_1219']))
def key(x):
    return hashlib.sha256(np.asarray(x[:128],dtype='<i4').tobytes()).hexdigest()
seen={key(x) for file in (o.parent/'1221_read8v7').glob('data_*.npz') for x in np.load(file)['ids']}
news=pq.read_table(paths['hrj_test_00000_of_00001_1219'],columns=['document']).column(0).to_pylist()
news_iter=iter(enumerate(news[3500:],3500))
info=[]; labs=[]
for split,n,shard,sz in [('fit',1024,272,145),('dev',512,273,145),('test',1536,274,145),('long',512,275,529)]:
    for d,stream in [('web',dclm(shard)),('news',news_iter)]:
        x=[];idx=[];short=dup=0
        for i,s in stream:
            ids=tok.encode(s[:sz*10+200],add_special_tokens=False).ids[:sz]
            if len(ids)<sz:
                short+=1;continue
            uid=key(ids)
            if uid in seen:
                dup+=1;continue
            seen.add(uid)
            labs.append(dict(split=split,domain=d,slot=len(x),shard=shard if d=='web' else 'xsum_test',idx=i,digest=uid))
            x.append(ids);idx.append(i)
            if len(x)==n:break
        assert len(x)==n
        f=o/f'data_{split}_{d}.npz'
        np.savez(f,idx=idx,ids=np.array(x,dtype=np.int32))
        r=dict(split=split,domain=d,n=n,tokens=sz,positions=n*16,first=idx[0],last=idx[-1],short=short,duplicates=dup,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        print(r,flush=True)
        info.append(r)
write(l/'documents.csv',info)
write(o/'documents_index.csv',labs)
