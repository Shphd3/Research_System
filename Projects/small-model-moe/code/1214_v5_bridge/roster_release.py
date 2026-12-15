"""Package the precise text-only sampler plus one full labeled minibatch. Hidden states remain on execution drive."""
from word_task import *
from pathlib import Path
import importlib.util
target=Path(os.environ['SYS'])/'daily_research_reports/1214/meeting_report/v5/data'
s=(Path(__file__).parent/'word_task.py').read_text()
sampler=s[s.index('def draw('):s.index('    # The hash uses')]
src='''"""Generate Chinese roster examples with NumPy. Output includes the intended supervision index.
Use Python 3.10+ and NumPy 1.22+. Example usage is in README.md. The optional CUDA mode
uses PyTorch CUDA. Bit streams may vary with GPU type. The verified first training batch is supplied.
Evaluation integrates independent codes analytically.
"""
from pathlib import Path
from types import SimpleNamespace
import json, argparse
import numpy as np

def bank():
    return json.loads(Path(__file__).with_name('roster-bank.json').read_text(encoding='utf8'))

'''+sampler.replace(',noz=False','')+'''
    return rid,qid,y,k,p

def examples(split='test',seed=17240,step=0,n=256,codes='none'):
    data=bank()
    side=data['partitions'].index(split)
    tab=SimpleNamespace(rid=np.asarray(data['record'][side]),qid=np.asarray(data['query'][side]))
    assert step>=0 and (step==0 or split=='train')
    ri,qi,y,k,p=draw(tab,seed,step,n,counts=(1024,64) if step==0 else None)
    bits=None
    if step>0 and codes=='cuda':
        import torch
        g=torch.Generator(device='cuda')
        g.manual_seed((seed<<28)+step)
        bits=torch.randint(0,2,(n,32,32),device='cuda',generator=g,dtype=torch.float32).to(torch.int32).cpu().numpy()
    elif step>0 and codes=='numpy':
        bits=np.random.default_rng([seed,step,99]).integers(2,size=(n,32,32))
    for i in range(len(y)):
        query=data['entries'][768+qi[i]]
        lines=[data['entries'][j] for j in ri[i]]
        assert all(x['split']==split for x in lines) and query['split']==split and query['rule']==k[i]
        weight=.95 if k[i]==0 else .025/(p[i]+1)/sum(1/j for j in range(1,13))
        row=dict(id=i,query=query['text'],records=[v['text'] for v in lines],correct_index=int(y[i])+1,
                 task=['只看姓氏','只看职业','两个条件'][k[i]],job=query['job'],
                 cluster=int(0 if k[i]==0 else 1+(k[i]-1)*12+p[i]),group_probability=weight)
        if bits is not None:
            row['codes']=[''.join(map(str,v)) for v in bits[i]]
            row['answer_code']=row['codes'][y[i]]
        yield row

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['train','dev','test','paraphrase'],default='test')
    p.add_argument('--seed',type=int,default=17240)
    p.add_argument('--step',type=int,default=0,help='0 for balanced evaluation. Positive step for --split train.')
    p.add_argument('--n',type=int,default=256)
    p.add_argument('--codes',choices=['none','numpy','cuda'],default='none')
    for example in examples(**vars(p.parse_args())):
        print(json.dumps(example,ensure_ascii=False,separators=(',',':')))
'''
(target/'make_roster.py').write_text(src,encoding='utf8')
z=np.load(WORK/'field2/bank.npz')
(target/'roster-bank.json').write_text(json.dumps(dict(partitions=FAMILY,record=z['record'].tolist(),query=z['query'].tolist(),
    entries=json.load(open(WORK/'field2/texts.json'))),ensure_ascii=False,separators=(',',':'))+'\n')
sp=importlib.util.spec_from_file_location('portable',target/'make_roster.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
def write(stem,examples):
    with open(target/(stem+'.jsonl'),'w') as fp:
        for r in examples:print(json.dumps(r,ensure_ascii=False,separators=(',',':')),file=fp)
audit={}
for name,key in [('wordsFit1',17140),('wordsFixed1',17240)]:
    rows=list(m.examples(seed=key));p=dict(np.load(WORK/name/'test_cases.npz'))
    q=m.bank()['entries']
    for j,e in enumerate(rows):
        assert e['correct_index']==p['y'][j]+1 and e['query']==q[768+800+p['qid'][j]]['text']
        assert e['records']==[q[384+t]['text'] for t in p['rid'][j]]
    audit[name]=len(rows)
    if name=='wordsFit1':
        original=[json.loads(a) for a in open(target/'roster-2560.jsonl')]
        assert len(rows)==len(original) and all(all(v[w]==e[w] for w in ['query','records','correct_index','task','cluster']) for e,v in zip(rows,original))
    else:write('roster-fixed-2560',rows)
seed(17221);tr=Table('fixed','train')
rows=list(m.examples('train',17221,1,256,'none'))
folder=WORK/'codeFull1'
audit0=json.load(open(folder/'checked.json'))
assert audit0['matched'] and audit0['sha']==sha(folder/'first.npz')
ref=dict(np.load(folder/'first.npz'))
b=draw(tr,17221,1,256)
for k,v in b.items():
    if k!='z':assert np.array_equal(v.cpu().numpy(),ref[k]),k
b['z']=torch.as_tensor(ref['z'],device='cuda')
texts=m.bank()['entries']
for i,v in enumerate(rows):
    assert v['correct_index']==int(ref['y'][i])+1
    assert v['query']==texts[768+ref['qid'][i]]['text'] and v['records']==[texts[z]['text'] for z in ref['rid'][i]]
    v['codes']=[''.join(map(str,m)) for m in (ref['z'][i]>0).astype(int)]
    v['answer_code']=v['codes'][ref['y'][i]]
idx=next(x for x in json.load(open(WORK/'wordsWarm1/result.json'))['all'] if x['rep']=='fixed')['accepted']['row']
h=torch.load(WORK/'wordsWarm1/fixed/accepted.pt',map_location='cuda',weights_only=False)
par={k:v[idx:idx+1] for k,v in h['model'].items()}
L=float(loss(scores(tr,b,par).softmax(-1),par['V'],b).mean())
val=np.load(WORK/'wordsFixed1/17221/scores.npz')['train'][0]
print('first',val,L,'max',np.max(abs(val-L)),flush=True)
assert np.max(abs(val-L))<.00001
write('roster-first-batch',rows)
print(audit,L,np.max(abs(val-L)),len(rows),sum(r['cluster']>0 for r in rows))
