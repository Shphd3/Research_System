"""Execution-side immutable data and run paths."""
import os, hashlib, json, time, shutil
from pathlib import Path
import numpy as np
ROOT=Path(os.environ.get('CE_HOME','/data/250010109/MoE_Router/experiments/1216_causal_experts'))
REPO=Path('/data/250010109/Research_System')
HERE=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def save(p,x):
    p=Path(p)
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)

def file_digests(files):
    """One digest per file, in input order. Only opt into threads for archived runs."""
    n=int(os.environ.get('CE_VERIFY_THREADS','1'))
    if n<1 or n>8: raise ValueError('CE_VERIFY_THREADS must be between 1 and 8')
    if n==1: return [sha(path) for path in files]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=n) as pool:
        return list(pool.map(sha,files))

def check_files(folder,records):
    keys=list(records)
    for k,h in zip(keys,file_digests([folder/k for k in keys]),strict=True):
        if records[k]!=h: raise AssertionError((folder,k))

def seal(folder,metadata):
    assert not (folder/'manifest.json').exists()
    paths=[p for p in sorted(folder.rglob('*')) if p.is_file()]
    files={str(p.relative_to(folder)):h for p,h in zip(paths,file_digests(paths),strict=True)}
    save(folder/'manifest.json',dict(metadata,files=files))
    print('sealed',folder.name,len(files),sha(folder/'manifest.json'),flush=True)

