"""Frozen native final token, field mean and visible-field canonical re-encoding.
The template only identifies which text to read. Job IDs never form score coordinates."""
from paired import *
from tokenizers import Tokenizer
import importlib.util
OLDGEN=Path(__file__).resolve().parents[1]/'1211_natural_retrieval/data.py'
def loadgen():
    spec=importlib.util.spec_from_file_location('e04data',OLDGEN)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
def catalog():
    src=loadgen()
    rt,qt,rm,qm,ridx,qidx,*_=src.rendered_tables()
    entries=[]
    for s,m in zip(rt+qt,rm+qm):
        if len(m)==5:split,i,j,t,p=m;kind=-1
        else:split,kind,i,j,t,p=m
        surname=src.SURNAMES[i]
        # Templates may mention a field marker more than once; require value occurrence to be unique.
        assert s.count(surname)==1,(s,surname)
        if p:assert s.count(p)==1,(s,p)
        entries.append(dict(text=s,surname=surname,job=p,split=split,rule=kind,template=t))
    return entries,ridx,qidx,len(rt)
def encode(entries):
    tok=Tokenizer.from_file(str(Path(CONFIG['tokenizer'])/'tokenizer.json'))
    words=list(dict.fromkeys((k,r[k]) for r in entries for k in ('surname','job') if r[k]))
    canon=[]
    for k,v in words:
        text=('登记的姓氏是' if k=='surname' else '登记的职业是')+'“'+v+'”。'
        canon.append(dict(text=text,surname=v if k=='surname' else '',job=v if k=='job' else ''))
    rows=[];spans=[]
    for r in entries+canon:
        seq=tok.encode(r['text'],add_special_tokens=False)
        fields=[]
        for k in ['surname','job']:
            if not r[k]:fields.append([]);continue
            a=r['text'].index(r[k]);b=a+len(r[k])
            indices=[j for j,(st,en) in enumerate(seq.offsets) if st<b and en>a]
            assert indices
            fields.append(indices)
        rows.append(dict(ids=seq.ids,target_id=0,distractor_id=0,query=len(seq.ids)-1))
        spans.append(fields)
    model=Native('qwen06',20,rows) # prefix ends after zero-based block 19
    y=model.cache.float().cpu().numpy()
    # Use the actual per-text path. Padded batch arithmetic is audited separately.
    padded=0.;rel=0.
    with torch.no_grad():
        for j,r in enumerate(rows):
            tokens=torch.as_tensor(r['ids'],device='cuda')[None,:]
            h=model.net.embed_tokens(tokens)
            for block in model.blocks[:20]:h=model.forward_one(h,block)
            single=h[0].float().cpu().numpy()
            z=y[j,:len(single)]
            padded=max(padded,float(np.max(abs(z-single))))
            rel=max(rel,float(np.linalg.norm(z-single)/np.linalg.norm(single)))
            z[:]=single
            if j%512==0:note('prefix',j,padded,rel)
    last=np.stack([t[len(r['ids'])-1] for t,r in zip(y,rows)])
    H=np.zeros((len(rows),2,y.shape[-1]),np.float32)
    for i,parts in enumerate(spans):
        for j,g in enumerate(parts):
            if len(g):H[i,j]=y[i,g].mean(0)
    # Verify one uncached text against the native block returned by a direct model call.
    with torch.no_grad():
        check=0.
        for k in (0,256,811,1302,1923,len(rows)-1):
            xx=torch.as_tensor(rows[k]['ids'],device='cuda')[None,:]
            dst=[]
            def hook(module,args,o):dst.append((o[0] if isinstance(o,tuple) else o).detach())
            handle=model.blocks[19].register_forward_hook(hook)
            model.net(input_ids=xx,use_cache=False);handle.remove()
            check=max(check,float(np.max(abs(dst[0][0].float().cpu().numpy()-y[k,:len(rows[k]['ids'])]))))
        assert check<.002,check
    cvec=np.zeros_like(H[:len(entries)])
    for i,r in enumerate(entries):
        for j,f in enumerate(['surname','job']):
            if r[f]:
                k=words.index((f,r[f]))
                cvec[i,j]=H[len(entries)+k,j]
    meta=dict(block=19,model=CONFIG['checkpoints']['qwen06'],device=torch.cuda.get_device_name(),max_hidden_error=check,padding_max=padded,padding_rel=rel,
              width=H.shape[-1],canon=canon,ids=[z['ids'] for z in rows],spans=spans)
    return last[:len(entries)],H[:len(entries)],cvec,meta

def pca(h,train,d,scale):
    keep=np.abs(h).sum(-1)>0
    f=h[train&keep].astype(float)
    u=f.mean(0,keepdims=True);m=f-u
    z,t,v=np.linalg.svd(m,full_matrices=False)
    r=min(d,int((t>1e-6*t[0]).sum()))
    a=np.zeros((len(h),d))
    a[keep,:r]=(h[keep]-u)@v[:r].T
    a[keep]*=scale/np.linalg.norm(a[keep],axis=1,keepdims=True)
    assert np.isfinite(a).all()
    return a.astype(np.float32),dict(center=u,axes=v[:r],components=r,ratio=(t[:r]**2).sum()/(t**2).sum())
def run(name):
    seed()
    target=WORK/name;target.mkdir()
    entries,ridx,qidx,nr=catalog()
    dump(target/'texts.json',entries)
    last,h,can,metadata=encode(entries)
    train=np.array([e['split']=='train' for e in entries])
    role=np.array([e['rule']==1 for e in entries])
    assert train.sum()==192+400
    arr=dict(record=ridx,query=qidx,nr=nr,train=train)
    out={};quality={}
    def fit(code,x,width,scale):
        vals,info=pca(x,train,width,scale)
        for k in ('center','axes'):out[code+'_'+k]=info.pop(k)
        quality[code]=info
        return vals
    arr['last']=fit('last',last,96,np.sqrt(64))
    for key,feat in [('span',h),('fixed',can)]:
        s=fit(key+'_s',feat[:,0],32,np.sqrt(32))
        p=fit(key+'_p',feat[:,1],32,np.sqrt(32))
        arr[key]=np.concatenate((s,p,s*role[:,None]),axis=1)
    np.savez_compressed(target/'bank.npz',**arr)
    np.savez_compressed(target/'coordinates.npz',**out)
    np.savez_compressed(target/'native.npz',last=last,span=h,fixed=can)
    dump(target/'verify.json',dict(source=sha(OLDGEN),script=sha(Path(__file__)),n=len(entries),nr=nr,pca=quality,**metadata))
    print(len(entries),nr,metadata['max_hidden_error'],quality)
if __name__=='__main__':run(sys.argv[1])
