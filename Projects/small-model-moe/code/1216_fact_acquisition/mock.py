"""Rebuild the engineering input from reserve and the two old examples, or verify it."""
import json,os,csv
from pathlib import Path
import numpy as np
v=Path(os.environ['V']);i=v.parents[2]/'1215_attention_update_allocation/inputs'
a=np.load(i/'input_build.npz')
ix={int(d):k for k,d in enumerate(a['docs'])}
docs=[int(r['doc']) for r in csv.DictReader((v/'web.csv').open()) if r['split']=='build' and r['action']=='reserve'][:64]
z={r['target']['fact']:r['target'] for r in map(json.loads,open(i/'panel.jsonl'))}
payload=dict(web=[a['qwen3'][ix[x]].tolist() for x in docs],docs=docs,examples=[z['5789578'],z['976488']])
assert len(docs)==64 and not set(docs)&set(json.loads((v/'web_ids.json').read_text())['build'])
if (v/'mock.json').exists():assert (v/'mock.json').read_text()==json.dumps(payload)
else:(v/'mock.json').write_text(json.dumps(payload))
