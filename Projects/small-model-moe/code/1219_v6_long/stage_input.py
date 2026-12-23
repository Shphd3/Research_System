"""Stage already encoded GPT-2 shards with the original V6 split, frequency bins and short-text rule."""
import os,hashlib,json,numpy as np, pathlib,concurrent.futures
from tokenizers import Tokenizer
D=pathlib.Path(os.environ['Z']);out=pathlib.Path('input');manifest=json.load(open(D/'manifest.json'))
tok=Tokenizer.from_file(manifest['tokenizer_path'])
assert hashlib.sha256(open(manifest['tokenizer_path'],'rb').read()).hexdigest()==manifest['tokenizer_sha256']
files=[f for f in manifest['train']['files'] if int(np.load(D/'train'/(f['file']+'.counts.npy'))[50256])==f['documents']][:81]
def check(f):
 x=np.memmap(D/'train'/f['file'],dtype='<u2',mode='r')
 assert hashlib.sha256(memoryview(x)).hexdigest()==f['sha256'] and len(x)==f['tokens'] and x[0]==50256 and x.max()==50256
 ids=np.r_[np.flatnonzero(x==50256),len(x)]
 assert len(ids)==f['documents']+1
 # UTF-8 uses at most four bytes per character. Each token holds at least one byte.
 small=np.flatnonzero(np.diff(ids)<=253)
 short=[]
 for start in range(0,len(small),2048):
  idx=small[start:start+2048]
  texts=tok.decode_batch([x[ids[i]+1:ids[i+1]].tolist() for i in idx],skip_special_tokens=False)
  short.extend((int(ids[i]),int(ids[i+1])) for i,t in zip(idx,texts) if len(t)<64)
 return short
tot_counts=np.zeros(50304,dtype=np.int64); n=0
with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool, (out/'train.tmp').open('wb') as stream:
 for j,(f,short) in enumerate(zip(files,pool.map(check,files))):
  x=np.memmap(D/'train'/f['file'],dtype='<u2',mode='r')
  counts=np.load(D/'train'/(f['file']+'.counts.npy'))
  assert counts.sum()==len(x)
  tot_counts[:50257]+=counts
  if short:
   mask=np.ones(len(x),bool)
   for a,b in short: mask[a:b]=False
   tot_counts-=np.bincount(x[~mask],minlength=50304)
   x=x[mask]
  # Move the first document marker of each shard to the end.
  assert x[0]==50256
  data=x[1:]
  if not j:
   np.save(out/'val.npy',data[:4096*1024].reshape(4096,1024))
   data=data[4096*1024:]
  stream.write(memoryview(data));stream.write(memoryview(x[:1]));n+=len(data)+1
  f['drop_lt64']=len(short)
  print(j+1,n,len(short),flush=True)
assert n>10000007168 and tot_counts.sum()==n+4096*1024
order=np.argsort(-tot_counts);cum=np.cumsum(tot_counts[order])/tot_counts.sum()
bucket=np.empty(50304,dtype=np.int64);bucket[order]=np.searchsorted([.5,.8,.95,.99],cum,side='left')
np.save(out/'tok_bucket.npy',bucket)
(out/'meta.json').write_text(json.dumps(dict(tokenizer='gpt2',tokenizer_sha256=manifest['tokenizer_sha256'],source_manifest=str(D/'manifest.json'),vocab=50304,eot=50256,seq=1024,train_tokens=n,train_seqs=n//1024,val_seqs=4096,val_tokens=4096*1024,bucket_sizes=np.bincount(bucket).tolist(),files=files),indent=2))
(out/'train.tmp').rename(out/'train.bin')
