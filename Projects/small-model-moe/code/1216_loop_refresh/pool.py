"""Pool only C and D for reader. Estimate by target occurrence, cluster by packed sequence."""
from measure import json,np,sha,OLD,OUT,TokenSequences,CONTEXT,Path
from tokenizers import Tokenizer
from scipy.stats import t
import csv
REPORT=Path(__file__).resolve().parents[4]/'daily_research_reports/1216/loop_literature'
b=OLD/'input/bins'
meta=json.loads((b/'manifest.json').read_text())
assert meta['tokenizer_sha256']==sha(Path(meta['tokenizer_path']))
tok=Tokenizer.from_file(meta['tokenizer_path'])
freq=np.load(b/'target_groups.npy')
loader=TokenSequences(str(b),'heldout',CONTEXT)
examples=[]
groups=[]
arrays={}
for offset in [5,11]:
    f=dict(np.load(OUT/f'replay{offset}.npz'))
    ix=f['idx']
    pos=f['pos']
    x=loader.get(ix.tolist()).numpy()
    y=x[np.arange(64)[:,None],pos+1]
    seen=np.zeros_like(y,dtype=bool)
    for r,seq in enumerate(x):
        last=np.full(50257,-1)
        start=0
        for col in range(len(seq)-1):
            if seq[col]==50256:start=col
            last[seq[col]]=col
            if col==0:k=0
            if k<pos.shape[1] and col==pos[r,k]:
                seen[r,k]=last[y[r,k]]>=start
                d=f['cum16'][r,k]-f['instant16'][r,k]
                if freq[y[r,k]]==0 and not seen[r,k] and d<-.30 and col-start>25:
                    text=tok.decode([int(y[r,k])])
                    if text.startswith(' ') and text.strip().isalpha() and len(text)>4:
                        examples.append(dict(panel='C' if offset==5 else 'D',index=int(ix[r]),column=int(col),id=int(y[r,k]),
                            word=text,prefix=tok.decode(seq[col-19:col+1].tolist()),p={k_:float(np.exp(-float(f[k_][r,k]))) for k_ in ['444','cum16','instant16','fifo16']}))
                k+=1
        assert k==pos.shape[1]
    groups.append((freq[y],seen))
    for key in ['444','344','434','443','fifo16','cum16','instant16']:
        arrays.setdefault(key,[]).append(f[key].astype(float))
(OUT/'cd_examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False))
freq,seen=(np.vstack(x) for x in zip(*groups))
a={k:np.vstack(v) for k,v in arrays.items()}
d={k:v-a['444'] for k,v in a.items()}
d.update({'cum-instant':a['cum16']-a['instant16'],'fifo-instant':a['fifo16']-a['instant16'],'V-K':a['443']-a['434'],'Q-V':a['344']-a['443']})
data=[]
reference=list(csv.DictReader((REPORT/'token.csv').open(encoding='utf-8-sig')))
def stat(x,mask):
    m=x[mask].mean()
    return m,((x-m)*mask).sum(1)/mask.sum()
def add(name,mask,k,other=None):
    m,u=stat(d[k],mask)
    if other is not None:
        q,r=stat(d[k],other);m-=q;u-=r
    width=np.linalg.norm(u)*np.sqrt(128/127)*t.ppf(.975,127)
    data.append(dict(panel='CD',group=name,n=mask.sum(),n2=other.sum() if other is not None else '',condition=k,
                    mean=m,lo=m-width,hi=m+width,native=a['444'][mask].mean() if other is None else ''))
    rs=[r for r in reference if r['panel'] in ('C','D') and r['group']==name and r['condition']==k]
    if rs and other is None:
        assert len(rs)==2 and sum(int(r['n']) for r in rs)==mask.sum()
        assert abs(m-sum(float(r['mean'])*int(r['n']) for r in rs)/mask.sum())<1e-10
for name,mask in [('all',freq>=0),('low',freq==0),('mid',freq==1),('high',freq==2)]:
    for key in d:
        add(name,mask,key)
        for tag,split in [('seen',seen),('new',~seen)]:add(name+'_'+tag,mask&split,key)
    add(name+'_seen-new',mask&seen,'cum-instant',mask&~seen)
add('high-low',freq==2,'cum-instant',freq==0)
with (REPORT/'pooled.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
print('cross-checks passed',len(data))
