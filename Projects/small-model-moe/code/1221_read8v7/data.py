import json, re
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
import sys
out=Path(sys.argv[1])
src=Path('/data/250010109/MoE_Router/experiments/1219_loop/hrj')
tok=Tokenizer.from_file(str(src/'gpt2-tokenizer.json'))
from data_wiki import wiki
def maths():
    for line in open('/data/share/MATH-500/test.jsonl'):
        a=json.loads(line)
        yield a['problem']+'\n'+a['solution']
d=np.load('.research/runtime/1220_kv/data/test_384.npy')
idx=np.r_[256:512,768:1024]
seen={tuple(x[:128]) for x in d[idx]}
assert len(seen)==len(idx)
np.savez(out/'data_dclm.npz',idx=idx,ids=d[idx,:145])
for name,stream in [('news',pq.read_table(src/'test-00000-of-00001.parquet',columns=['document']).column(0).to_pylist()),('wiki',wiki()),('math',maths())]:
    xs=[]; ids=[]
    for i,s in enumerate(stream):
        x=tok.encode(s,add_special_tokens=False).ids
        key=tuple(x[:128])
        if len(x)<145 or key in seen: continue
        seen.add(key)
        xs.append(x[:145]);ids.append(i)
        if len(xs)==512:break
    print(name,len(xs),ids[-1])
    np.savez(out/f'data_{name}.npz',idx=ids,ids=xs)
