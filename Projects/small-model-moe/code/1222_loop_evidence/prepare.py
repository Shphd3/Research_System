"""Disjoint panels, registry audit, checkpoint digests. No model inference."""
import csv, hashlib, io, json, os, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
import torch,zstandard
out=Path(os.environ['EV_OUT']); log=Path(os.environ['EV_LOG'])
paths={x['id']:Path(x['locations'][0]['path']) for x in json.load(open(log/'assets.json'))['assets']}
tok=Tokenizer.from_file(str(paths['hrj_gpt2_tokenizer_1219']))
def digest(x):return hashlib.sha256(np.asarray(x[:128],dtype='<i4').tobytes()).hexdigest()
def sha(f):
    with open(f,'rb') as z:return hashlib.file_digest(z,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else bsha(z)
def bsha(z):
    h=hashlib.sha256()
    for v in iter(lambda:z.read(1<<20),b''):h.update(v)
    return h.hexdigest()
def write(f,rows):
    with open(f,'w',newline='') as fd:
        w=csv.DictWriter(fd,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def web(j):
    s=paths[f'h16_dclm_{j}']
    assert str(s) not in (out.parent/'1219_v6_long/input/meta.json').read_text()
    with open(s,'rb') as fd,io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fd),encoding='utf8') as txt:
        for k,r in enumerate(txt):yield k,json.loads(r)['text']
def make():
    seen=set()
    for z in ['1221_loopstudy','1221_read8v7']:
        for a in (out.parent/z).glob('data_*.npz'):
            seen.update(digest(v) for v in np.load(a)['ids'])
    for x in np.load(out.parent/'1221_loopstudy/matched.npz')['ids']:
        seen.update([digest(x),digest(x[384:])])
    print('excluded prior hashes',len(seen))
    news=pq.read_table(paths['hrj_test_00000_of_00001_1219'],columns=['document']).column(0).to_pylist()
    rows=[];keys=[]
    for split,j,n,L in [('pilot',278,8,161),('fit',264,1024,161),('cal',265,512,161),('web',266,1024,161),('hold',267,1024,161),('news',0,512,161),('challenge',268,1024,161),('long',269,384,529)]:
        stream=web(j) if j else enumerate(news[10530:],10530)
        xs=[];ix=[];dup=short=0
        for i,s in stream:
            x=tok.encode(s[:10*L+512],add_special_tokens=False).ids[:L]
            if len(x)<L:short+=1;continue
            h=digest(x)
            if h in seen:dup+=1;continue
            seen.add(h)
            keys.append(dict(split=split,slot=len(xs),shard=j or 'xsum_test',row=i,prefix=h))
            xs.append(x);ix.append(i)
            if len(xs)==n:break
        assert len(xs)==n or not j and len(xs)>64
        f=out/f'{split}.npz'
        np.savez(f,ids=np.asarray(xs,np.int32),row=ix)
        rows.append(dict(split=split,shard=j or 'xsum_test',documents=len(xs),tokens=L,first=ix[0],last=ix[-1],short=short,duplicates=dup,sha256=sha(f)))
        print(rows[-1],flush=True)
    write(log/'documents.csv',rows);write(out/'documents_index.csv',keys)
def weights():
    rows=[]
    for id_,path in paths.items():
        if 'read8_' not in id_:continue
        obj=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        cfg=obj['config']; arm,step=id_.split('_')[-2:]
        for key in ['train_d3_v6_ceiling.py','v7_arch.py','train_qwen3_vs_loop.py']:
            src=path.parent.parent/'src'/key
            assert sha(src)==cfg['source_sha256'][key]
        assert list(obj['arms'])==[arm] and obj['step']==int(step)
        assert cfg['model']['kv_refresh_loops']==[1,2,4,7] and cfg['model']['stride']==1
        # verify all floating tensors before using a snapshot
        state=obj['arms'][arm]
        assert all(bool(torch.isfinite(t).all()) for t in state.values())
        rows.append(dict(checkpoint=id_,step=int(step),seed=cfg['model']['seed'],nkeys=len(state),bytes=path.stat().st_size,sha256=sha(path),source=cfg['source_sha256']['v7_arch.py']))
        print(rows[-1],flush=True)
    write(log/'weights.csv',rows)
if __name__=='__main__':make();weights()
