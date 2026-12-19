"""Nine frequency interventions with matched DCLM backgrounds. No class tokens in the stream."""
from util import *
from real_results import verify,dump
from topic_inventory import read_docs,source,TOPICS,ID,ident
from tokenizers import Tokenizer
from collections import Counter
import re,sys

BACKGROUND=65536
SEQ=257
TOKENS=8192
KEY=32
B=1000003
NHELD=256
HIGH=4096
SALTS={'train':83722,'test':67137,'valid':98012}
def ngrams(x):
    assert x.ndim==2 and x.shape[1]>=KEY
    f=np.lib.stride_tricks.sliding_window_view(x,KEY,axis=1)
    coeff=np.power(np.uint64(B),np.arange(KEY,dtype=np.uint64))
    return f.astype(np.uint64,copy=False)@coeff
def index(x):
    ans=np.empty((len(x),x.shape[1]+1-KEY),dtype=np.uint64)
    for j in range(0,len(x),512):ans[j:j+512]=ngrams(x[j:j+512])
    ans=ans.reshape(-1)
    ans.sort()
    return ans
def disjoint(x,keys):
    # Hash collisions can only drop candidates. An identical block always results in exclusion.
    if not len(keys):return np.ones(len(x),bool)
    result=[]
    for j in range(0,len(x),512):
        u=ngrams(x[j:j+512])
        k=keys.searchsorted(u).clip(max=len(keys)-1)
        result.append((keys[k]!=u).all(1))
    return np.concatenate(result)
def segments(v,tok,i,n=8):
    t=source(v,i)
    assert t.is_file()
    items=[];left=0
    for a,txt in read_docs(t):
        if len(txt)<550 or '\n\n' not in txt:continue
        title,body=txt.split('\n\n',1)
        if len(title)>140 or '\n' in title or not title.strip() or len(body)<500:continue
        # Hash ordering samples uniformly over eligible records after the collision filter.
        items.append((a,ident(title),ident(body[:1200]),txt[:10000]))
    return items

def select(t,part,tok,blocks,seen,meta,high):
    topic=TOPICS[t]
    rng=np.random.default_rng(SALTS[part]+t)
    raw=segments(topic,tok,part)
    n=len(raw)
    rng.shuffle(raw)
    unique=[]
    for a,title,start,x in raw:
        if title in seen[0] or start in seen[1]:continue
        seen[0].add(title);seen[1].add(start)
        if len(unique)<12288:unique.append((a,title,start,x))
    nmax=8 if part=='train' else 1
    want=high if part=='train' else NHELD
    candidates=[];ids=[]
    for j in range(0,len(unique),256):
        bucket=unique[j:j+256]
        a=tok.encode_batch([x[3] for x in bucket],add_special_tokens=False)
        for z,r in zip(a,bucket):
            ar=np.asarray(z.ids[:nmax*SEQ],dtype='uint16')
            count=len(ar)//SEQ
            for off,row in enumerate(ar[:count*SEQ].reshape(count,SEQ)):
                ids.append((t,r[0],off,r[1],r[2]))
                candidates.append(row)
        if len(ids)>=max(2*want,512):break
    assert len(ids)
    X=np.stack(candidates)
    ok=disjoint(X,blocks)
    tag=np.array(ids,dtype=[('domain','i4'),('offset','i8'),('window','i4'),('title','V32'),('body','V32')])
    ordering=np.flatnonzero(ok)
    rng.shuffle(ordering)
    keep=[]
    for i in ordering:
        fp=hashlib.sha256(X[i].tobytes()).digest()
        if fp in seen[2]:continue
        seen[2].add(fp);keep.append(i)
        if len(keep)==want:break
    row=dict(topic=topic,split=part,filtered=n,unique=min(len(unique),12288),windows=len(X),
             overlap=int((~ok).sum()),selected=len(keep),docs=len(np.unique(tag['offset'][keep])))
    meta.append(row)
    print(row,flush=True)
    return X[keep],tag[keep]

def mix_ids(high):
    assert high%16==0 and high>=1024
    h,m,l=high,high//4,high//16
    def span(d,n):
        return BACKGROUND+d*h+np.arange(n)
    plans=[];desc=[]
    for rotation in range(3):
        for absent in range(3):
            frequencies=np.zeros(9,dtype='int64')
            status=[];small=[];large=[];who=[]
            for p in range(3):
                low=3*p+(rotation+p)%3
                mid=3*p+(rotation+p+1)%3
                heavy=3*p+(rotation+p+2)%3
                frequencies[low]=l
                small.append(span(low,l))
                if absent!=p:
                    frequencies[mid]=m;frequencies[heavy]=h
                    large.extend([span(mid,m),span(heavy,h)])
                    who.extend([(p,'medium'),(p,'head')])
                status.append(dict(tail=low,medium=mid,head=heavy,has_siblings=p!=absent))
            ids=np.concatenate([np.arange(BACKGROUND),*small,*large])
            assert len(ids)==len(np.unique(ids))==BACKGROUND+3*l+2*(m+h)
            plans.append(ids.astype('int32'))
            desc.append(dict(case=3*rotation+absent,rotation=rotation,absent=absent,parents=status,
                             frequencies=frequencies.tolist(),sibling_blocks=who))
    return np.stack(plans),desc
def validate_plans(plans,desc,high):
    a=np.array([r['frequencies'] for r in desc])
    for j in range(9):
        assert sorted(a[:,j])==[0,0,high//16,high//16,high//16,high//4,high//4,high,high]
    for i,z in enumerate(plans):
        assert np.array_equal(z[:BACKGROUND],np.arange(BACKGROUND))
        v=z[BACKGROUND:]-BACKGROUND
        assert np.array_equal(np.bincount(v//high,minlength=9),a[i])
    t=BACKGROUND+3*high//16
    assert all((plans[i:i+3,:t]==plans[i:i+1,:t]).all() for i in (0,3,6))
    return True

def build(name):
    folder=ROOT/'text'
    prior=verify(folder);checks=verify(ROOT/'m2d2_audit')
    assert checks['source']==ID and checks['topics']==TOPICS
    assert all(sha(k)==v for k,v in checks['paths'].items())
    raw=np.load(folder/'train.npy',mmap_mode='r')
    assert raw.shape[1]==SEQ and raw.dtype==np.uint16
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    assert tok.get_vocab_size()==TOKENS
    # Enforce both validation and test are out of the whole DCLM training split.
    seen=(set(),set(),set())
    blocks=index(raw)
    print('reference',len(blocks),flush=True)
    log=[];data={};tags={}
    tok.enable_truncation(max_length=SEQ)
    for s in ('test','valid'):
        inputs=[select(t,s,tok,blocks,seen,log,HIGH) for t in range(9)]
        assert all(len(v[0])==NHELD for v in inputs)
        namekey='eval' if s=='test' else 'dev'
        data[namekey],tags[namekey]=[np.concatenate(v) for v in zip(*inputs)]
        if s=='test':
            blocks=np.concatenate((blocks,index(data[namekey])))
            blocks.sort()
    del blocks
    held=np.concatenate([data['eval'],data['dev']]);forbid=index(held)
    tok.enable_truncation(max_length=SEQ*8)
    train=[select(t,'train',tok,forbid,seen,log,HIGH)for t in range(9)]
    high=min([HIGH]+[len(v[0]) for v in train])//512*512
    if high<HIGH:print('downsampling all subdomains',high)
    assert high>=1024
    plans,description=mix_ids(high)
    assert validate_plans(plans,description,high)
    tags['bank']=np.concatenate([z[1][:high] for z in train])
    data['train']=np.concatenate([raw[:BACKGROUND],*[z[0][:high] for z in train]])
    assert disjoint(data['train'],forbid).all()
    assert disjoint(data['dev'],index(data['eval'])).all()
    counts=np.bincount(raw[:BACKGROUND,1:].ravel(),minlength=TOKENS)
    order=np.lexsort((np.arange(TOKENS),-counts))
    group=np.empty(TOKENS,dtype=np.int64)
    group[order]=np.searchsorted([.5,.8,.95,.99],counts[order].cumsum()/counts.sum(),side='left')
    assert all(z.shape[1]==SEQ and z.max()<TOKENS for z in data.values())
    out=ROOT/name;out.mkdir()
    for s,z in data.items():np.save(out/(s+'.npy'),z)
    for s,z in tags.items():np.save(out/(s+'_index.npy'),z)
    np.save(out/'groups.npy',group);np.save(out/'counts.npy',counts);np.save(out/'plans.npy',plans)
    np.save(out/'case_counts.npy',np.stack([np.bincount(data['train'][ids,1:].ravel(),minlength=TOKENS) for ids in plans]))
    save(out/'assignments.json',description);dump(out/'sampling.csv',log)
    for f in ['topic_data.py','topic_inventory.py','util.py']:shutil.copy(HERE/f,out)
    shutil.copy(folder/'tokenizer.json',out)
    seal(out,dict(kind='text',source=[ID,'ce1216_text'],ref=sha(folder/'manifest.json'),raw=sha(ROOT/'m2d2_audit/manifest.json'),
                  vocab=TOKENS,span=SEQ-1,bank=len(data['train']),train=plans.shape[1],dev=len(data['dev']),eval=len(data['eval']),
                  high=high,background=BACKGROUND,wiki_plans=len(plans),topics=TOPICS,
                  groups='prediction frequency on fixed DCLM background',tokenizer='ce1216_text',overlap_checked=KEY))
if __name__=='__main__':build(sys.argv[1])

