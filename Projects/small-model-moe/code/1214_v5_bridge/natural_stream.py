"""Literal frequencies and a reproducible task from unchanged DCLM word sequences."""
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np,os,json,csv,hashlib,re,io,time
import zstandard
BASE=Path(os.environ['BASE']);WORK=Path(os.environ['WORK'])
DATA=Path('/data/250010109/training_data_views/dclm_pair_v1')
TK=Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official/tokenizer.json')
N=2**26;batch=8192;eos=151645
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(8<<20),b''):h.update(buf)
    return h.hexdigest()
def fcsv(fn,rows):
    with fn.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(fn,info):
    with fn.open('x') as f:json.dump(info,f,ensure_ascii=False,indent=2,allow_nan=False)
def arrays(prefix):
    return dict(np.load(WORK/'stream'/f'{prefix}.npz'))
def streamfile(which):
    man=json.loads((DATA/'manifest.json').read_text())
    return DATA/'train'/man['training_files'][0]['relative_path'] if which=='train' else DATA/'validation/validation.bin'
def data(which):
    return np.memmap(streamfile(which),'uint32','r')[:N]
def verify(t):
    tok=sha(TK)
    assert tok=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    src=BASE/'1121_sae_corpus_model/source/original.jsonl.zst'
    ids=data('hold');p=0
    with src.open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as z,io.TextIOWrapper(z,encoding='utf-8') as lines:
        for i,l in enumerate(lines):
            a=t.encode(json.loads(l)['text'],add_special_tokens=False).ids
            np.testing.assert_array_equal(a,ids[p:p+len(a)])
            assert ids[p+len(a)]==eos
            p+=len(a)+1
            if i==99:break
    return dict(tokenizer_sha=tok,raw_equal_docs=100,raw_equal_incl_eos=p,manifest=sha(DATA/'manifest.json'))
cues={'author':[' written by',' Written by',' author of',' Author of',' author:',' Author:'],
      'director':[' directed by',' Directed by',' director:',' Director:',' directed the film'],
      'genre':[' genre:',' Genre:',' genre is',' genre was',' genres:',' Genres:'],
      'screenwriter':[' screenplay by',' Screenplay by',' screenwriter:',' Screenwriter:',' script by',' Script by']}
def generate(t,which,dest):
    x=data(which)
    assert x.size==N and x.max()<t.get_vocab_size()
    valid=(x!=eos)&(np.roll(x,1)!=eos);valid[0]=False
    doc=(x==eos).cumsum(dtype=np.int32); start=np.r_[0,np.flatnonzero(x==eos)+1]
    n=valid.reshape(-1,batch).sum(1)
    voc=t.get_vocab();cap=np.zeros(len(voc),bool)
    for s,u in voc.items():
        if re.fullmatch(r'Ġ[A-Z][a-z]{2,}',s):cap[u]=True
    marks=cap[x];spots=np.flatnonzero(marks[1:]&marks[:-1])+1
    lab=np.zeros(N,dtype='uint8'); matched={}; phrase={}
    # Fixed, ordered prefix rules. End the token span before the actual next target.
    for j,(k,keys) in enumerate(cues.items(),1):
        for s in keys:
            ids=t.encode(s,add_special_tokens=False).ids
            z=np.flatnonzero(x==ids[-1])+1
            z=z[(z<N)&(z>=len(ids))]
            for u,i in enumerate(ids):z=z[x[z-len(ids)+u]==i]
            z=z[valid[z] & (lab[z]==0)]
            lab[z]=j;phrase[s]=len(z)
        matched[k]=np.flatnonzero(lab==j)
    matched['cue_any']=np.flatnonzero(lab)
    rm=np.flatnonzero(marks)
    # Find previous and second-previous occurrence of each first word within the document.
    ind=np.argsort(x[rm],kind='stable')
    ix=rm[ind]; last=np.full(N,-1000,dtype=np.int32)
    ok=x[ix[1:]]==x[ix[:-1]]
    last[ix[1:][ok]]=ix[:-1][ok]
    prior=last[spots-1]+1
    d=spots-prior
    eligible=(d>=8)&(d<=127)&(prior>=1)
    spots=spots[eligible];prior=prior[eligible];d=d[eligible]
    # Visible history extends at most 128 token positions, no document transition.
    begin=np.maximum(spots-128,start[doc[spots]])
    keep=(x[spots]==x[prior])&(prior-1>=begin)&(last[prior-1]<begin)&(x[spots]!=x[spots-1])
    spots=spots[keep];prior=prior[keep];d=d[keep];begin=begin[keep]
    assert (doc[spots]==doc[prior-1]).all()
    group=np.searchsorted([32,64,96],d,side='right')
    for j in range(4):matched['repeat'+str(j)]=spots[group==j]
    matched['repeat_any']=spots
    summary=[]
    for k,z in matched.items():
        count=np.bincount(z//batch,minlength=N//batch)
        pp=len(z)/int(n.sum())
        summary.append(dict(stream=which,label=k,raw_slots=N,valid=int(n.sum()),n=len(z),
             distinct_docs=len(np.unique(doc[z])),per_million=1e6*pp,batches=len(n),zero=int((count==0).sum()),
             zero_fraction=float((count==0).mean()),iid=float(np.mean((1-pp)**n)),mean=float(count.mean()),
             sd=float(count.std(ddof=1)),var_over_mean=float(count.var(ddof=1)/count.mean()) if count.mean() else 0))
    # Select role-free ordinary tokens and a true fixed-length language-model stream separately.
    words=' the of an a was is are by from on in to it at as his her their and with for or that which its be had has who were'.strip().split()
    fn=[t.encode(' '+w,add_special_tokens=False).ids for w in words];assert all(len(w)==1 for w in fn)
    fids=np.array([w[0] for w in fn])
    rng=np.random.default_rng(7500+(which=='hold'))
    # Uniformly sample 1 fixed-length window per distinct eligible document. Exclude first 256 original documents.
    docs=np.flatnonzero(np.diff(start)>=130);docs=docs[docs>=256]
    picks=rng.choice(docs,size=6144,replace=False)
    ends=np.array([rng.integers(start[i]+128,start[i+1]-1) for i in picks])
    seq=x[ends[:,None]+np.arange(-128,1)]
    assert not (seq==eos).any()
    # Additional pool for the independent ordinary continuation experiment.
    a=np.flatnonzero(np.isin(seq[:,64:],fids).any(axis=1))[:2048]
    ends_fn=np.array([ends[i]-64+rng.choice(np.flatnonzero(np.isin(seq[i,64:],fids))) for i in a])
    np.savez_compressed(dest/(which+'.npz'),positions=spots,dist=d,group=group,begin=begin,doc=doc[spots],end_windows=ends,
                          end_fn=ends_fn,fn=fids,counts=n,**matched)
    dump(dest/(which+'.json'),dict(file=str(streamfile(which)),sha256_covered=hashlib.sha256(x).hexdigest(),phrases=phrase,
            token_count=N,n_docs=len(start),function=len(a),eligible_capital_pairs=int(keep.size),categories=cues))
    print(which,len(start),summary[-1])
    return summary
if __name__=='__main__':
    dest=WORK/'stream';dest.mkdir()
    t=Tokenizer.from_file(str(TK))
    dump(dest/'check.json',verify(t))
    res=[]
    for s in ('train','hold'):res.extend(generate(t,s,dest))
    fcsv(dest/'frequency.csv',res)
    print('finished',flush=True)
