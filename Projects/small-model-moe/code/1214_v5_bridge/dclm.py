"""Document-aligned real word repetitions and unaltered continuation references."""
from natural_stream import *
from collections import Counter
def panel():
    t=Tokenizer.from_file(str(TK))
    cap=np.zeros(t.get_vocab_size(),bool)
    for s,i in t.get_vocab().items():
        if re.fullmatch('Ġ[A-Z][a-z]{2,}',s):cap[i]=True
    x=data('train');f=np.bincount(x,minlength=len(cap))
    alt_pool=np.flatnonzero(cap&(f>10))
    alt_pool=alt_pool[np.argsort(f[alt_pool])]
    rng=np.random.default_rng(121416)
    previous=set();seen=[]
    for stream in ['train','hold']:
        x=data(stream);z=arrays(stream);fn=set(z['fn']);docs=set()
        for j in range(4):
            count=0;inds=np.flatnonzero(z['group']==j);rng.shuffle(inds)
            for h in inds:
                e=z['positions'][h];d=z['dist'][h];s=z['begin'][h];doc=int(z['doc'][h]);prefix=x[s:e]
                key=(int(x[e-1]),int(x[e]))
                if key in previous or doc in docs:continue
                if (prefix==key[1]).sum()!=1:continue
                last=np.flatnonzero(x[e:e+33]==eos)
                end=int(e+(last[0] if len(last) else 33))
                candidates=[u for u in range(int(e)+1,end) if x[u] in fn]
                if not candidates:continue
                ordinary=candidates[0]
                choices=[a for a in np.flatnonzero(cap[prefix]) if prefix[a] not in key and (prefix==prefix[a]).sum()==1 and abs((e-s-a)-d)>=2]
                if not choices:continue
                other=min(choices,key=lambda a:abs((e-s-a)-d))
                mid=np.searchsorted(f[alt_pool],f[key[1]])
                alts=[i for i in alt_pool[max(0,mid-96):mid+96] if not (x[s:ordinary+1]==i).any()]
                if not alts:continue
                w=int(rng.choice(alts))
                docs.add(doc);previous.add(key)
                seen.append(dict(split=stream,group=j,doc=doc,position=int(e),distance=int(d),start=int(s),other=int(s+other),
                       fn_position=int(ordinary),alt=w,first=key[0],target=key[1],freq_train=int(f[key[1]]),freq_alt=int(f[w])))
                count+=1
                if count==64:break
            assert count==64
    return seen
def make(meta):
    x={s:data(s) for s in ['train','hold']}
    bank=[];tests=[]
    for z in meta:
        arr=x[z['split']];e=z['position'];s=z['start'];j=e-z['distance'];h=z['other'];a=z['alt']
        for role,stop in [('rep',e),('fn',z['fn_position'])]:
            for mode in ['original','replace','control']:
                ids=arr[s:stop].tolist()
                assert ids[j-s]==z['target'] and j-s>=1
                if mode=='replace':
                    ids[j-s]=a
                    if role=='fn':ids[e-s]=a
                if mode=='control':ids[h-s]=a
                assert int(arr[stop])!=a
                r=dict(z,role=role,mode=mode,ids=ids,query=len(ids)-1,target_id=int(arr[stop]),distractor_id=a,
                       evidence=[j-s],distractor=[h-s],stratum='d'+str(z['group']))
                if mode=='original':bank.append(r)
                else:tests.append(r)
    return bank,tests
if __name__=='__main__':
    dst=WORK/'repeated';dst.mkdir()
    labels=panel()
    fcsv(dst/'indices.csv',labels)
    dump(dst/'index.json',labels)
    a,b=make(labels)
    print('n',len(labels),len(a),len(b),'max sequence',max(len(t['ids']) for t in a))
    print('matching',np.mean([abs(np.log((x['freq_train']+1)/(x['freq_alt']+1))) for x in labels]))
