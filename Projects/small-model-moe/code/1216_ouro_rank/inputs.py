"""One document per sequence. Distinct prefixes, native tokenizer, no document crossings."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT=Path(os.environ['OURO_DATA'])
MODEL=ROOT/'input/ouro'
TEXT=ROOT.parent/'1205_looped_layer_exp1/input/heldout_global10_local9_00000.jsonl.zst'
WEIGHT_SHA='58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af'
RANKS=[16,64,128,256,512,768,1024,1280,1536,1792,1920,2048]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()

def prepare():
    from tokenizers import Tokenizer
    import zstandard
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    docs,rows,seen=[],[],set()
    with zstandard.open(TEXT,'rt') as f:
        for i,line in enumerate(f):
            text=json.loads(line)['text']
            ids=tuple(tok.encode(text,add_special_tokens=False).ids[:129])
            if len(ids)<129 or ids in seen:continue
            seen.add(ids)
            docs.append({'row':i,'text_sha256':hashlib.sha256(text.encode()).hexdigest()})
            rows.append(ids)
            if len(rows)==32:break
    arr=np.asarray(rows,dtype=np.int64)
    assert arr.shape==(32,129) and 0<=arr.min()<=arr.max()<49152
    np.save(ROOT/'input/panels.npy',arr)
    meta={'sha256':{str(f):sha(f) for f in (TEXT,MODEL/'tokenizer.json',ROOT/'input/panels.npy')},
          'rows':docs,'panel_size':16,'targets_per_row':128}
    (ROOT/'input/panels.json').write_text(json.dumps(meta,indent=2))
    print(arr.shape, meta['sha256'])
if __name__=='__main__':prepare()
