import numpy as np,sys,os
from pathlib import Path
from tokenizers import Tokenizer
O,L=map(Path,sys.argv[1:3])
R=O.parent; S=R/'1221_read8v7'
models=['base','full30']
domains=['dclm','news','wiki','math']
tok=Tokenizer.from_file(str(R/'1219_loop/hrj/gpt2-tokenizer.json'))
def cat(parts):return np.concatenate(parts)
rows=cat([np.load(S/f'data_{d}.npz')['ids'] for d in domains])
docdom=cat([np.repeat(d,len(np.load(S/f'data_{d}.npz')['ids'])) for d in domains])
dom=np.repeat(docdom,16)
y=rows[:,129:].reshape(-1)
doc=np.repeat(np.arange(len(rows)),16)
def old(m):
    results=[dict(np.load(S/f'{m}_{d}.npz')) for d in domains]
    a={k:cat([x[k] for x in results]) for k in results[0]}
    assert (a['target']==rows[:,129:]).all()
    return a
ref=np.bincount(np.load('.research/runtime/1220_kv/data/train_384.npy').ravel(),minlength=50304)
def decode(t):return tok.decode([int(t)])
def shape(t):
    s=decode(t)
    z=s.strip()
    a=0 if z.isascii() and z.isalpha() and z.islower() else 1 if z.isascii() and z.isalpha() else 2 if z.isdigit() else 3 if all(not j.isalnum() for j in z) else 4
    return a+5*int(s.startswith(' '))
def counts(k,at):
    # The last k input tokens vs all earlier k-grams; at=1 includes the target.
    windows=np.lib.stride_tricks.sliding_window_view(rows,k,axis=1)
    out=[]
    for p in range(128+at,144+at):
        end=p-k+1
        out.append((windows[:,:end]==windows[:,end:end+1]).all(2).sum(1))
    return np.stack(out,1)
