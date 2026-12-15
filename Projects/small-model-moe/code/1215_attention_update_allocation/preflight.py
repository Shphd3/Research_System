"""Validate the original discovery and evaluation records before collecting any new activations."""
import csv, hashlib, json, collections
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve()
REPO=HERE.parents[4]
ROOT=Path('/data/250010109/MoE_Router/experiments/1215_attention_update_allocation')
I=ROOT/'inputs'
ds=list(csv.DictReader((I/'documents.csv').open()))
assert len(ds)==len(set(x['doc'] for x in ds))==len(set(x['text_sha256'] for x in ds))==53248
for split in ['sae_fit','sae_dev','build','fresh','replicate']:
    arr=np.load(I/f'input_{split}.npz')
    rows=sorted([r for r in ds if r['split']==split],key=lambda x:int(x['position']))
    assert np.array_equal(arr['docs'],[int(x['doc']) for x in rows])
    for model in ['qwen35','qwen3']:
        assert arr[model].shape==(len(rows),65)
        assert all(hashlib.sha256(np.asarray(ids[:64],dtype='<i4').tobytes()).hexdigest()==r[model+'_sha256'] for ids,r in zip(arr[model],rows))
print('validated',len(ds),'native paired inputs')
p=I/'panel.jsonl'
assert hashlib.sha256(p.read_bytes()).hexdigest()==json.load((I/'manifest.json').open())['panel_sha256']
qa=[json.loads(x) for x in p.read_text().splitlines()]
assert all(x['query']==len(x['ids'])-1 for x in qa)
print('QA',collections.Counter(x['split'] for x in qa))
csvfile=REPO/'research/small-model-moe/main/explore/1208_token_frequency_pca/figures/L23_attention_out.csv'
rows=list(csv.DictReader(csvfile.open()))
out={}
for pc in (1,2):
    d={}
    for r in rows:
        if r['split']!='pooled' or r['scope']!='all' or int(r['pc'])!=pc:continue
        a=d.setdefault(r['frequency_bin'],dict(n=int(r['tokens']),hits=0,count=0,sq=int(r['tokens'])*float(r['mean_z_squared'])))
        a['hits']+=int(r['count'])*(int(r['activation_order_high_to_low'])<=2)
        a['count']+=int(r['count'])
    norm=sum(z['sq'] for z in d.values())
    for k,a in d.items():
        assert a['n']==a['count']
        a['energy_share']=a['sq']/norm
        if k in ['1–4','≥1,000']:print(pc,k,a['hits'],a['n'],round(a['hits']/a['n'],6),round(a['energy_share'],6))
    assert sum(z['n'] for z in d.values())==1310720
    out[pc]=d
(I/'history.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
