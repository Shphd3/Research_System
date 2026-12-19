"""A8. Re-run the complete prediction for each held-out row with exactly one gate overwritten."""
from route_repair import *

@torch.no_grad()
def replay(prep,tag,batch=32,graph=True):
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    assert batch==32
    src=provenance()
    p=ROOT/prep
    meta=verify(p)
    assert meta['checkpoint']==src['weights'] and meta['holdout']==sha(DOCS/'eval.npy')
    for f,v in meta['files_from'].items():assert sha(ROOT/f/'manifest.json')==v
    dst=ROOT/tag
    state=dict(exact_rows=meta['n'],source=sha(p/'manifest.json'),checkpoint=src['weights'],
               script=sha(HERE/'route_replay.py'),batch=batch,graph=graph)
    if not dst.exists():
        dst.mkdir()
        save(dst/'base.json',state)
        shutil.copy(HERE/'route_replay.py',dst)
    assert json.load(open(dst/'base.json'))==state and not (dst/'manifest.json').exists()
    m=restore(Path(src['parent'])).requires_grad_(False)
    assert not m.training and tuple(m.intra_layers)==(1,3)
    r=dict(np.load(p/'rows.npz'))
    n=len(r['doc'])
    assert n==meta['n'] and len(set(zip(r['doc'],r['pos'])))==n
    rows=np.load(DOCS/'eval.npy')
    assert np.array_equal(rows[r['doc'],r['pos']+1],r['target'])
    # Preserve the original lane within a batch, including the input storage stride.
    # Batched GEMMs can use different reduction paths for differently aligned addresses.
    chunks=[np.where(r['doc']%batch==k)[0] for k in range(batch)]
    mx=max(map(len,chunks))
    layout=np.full((mx,batch),-1)
    for k,g in enumerate(chunks):layout[:len(g),k]=g
    padded=layout.ravel().clip(min=0)
    unpad=np.flatnonzero(layout.ravel()>=0)
    unpad=unpad[np.argsort(padded[unpad])]
    assert np.array_equal(padded[unpad],np.arange(n))
    where=torch.tensor(r['pos'][padded].reshape(-1,batch),device='cuda',dtype=torch.long)
    docs=torch.tensor(rows[r['doc'][padded]].astype(np.int64),device='cuda').reshape(-1,batch,257)
    ar=torch.arange(batch,device='cuda')
    t=where[0].clone();xy=docs[0].clone()
    v=torch.zeros(batch,32,4,device='cuda')
    def override(i,key,logits,gate):
        if i==0:return gate
        assert i==1 and gate.shape==(batch,256,32,4)
        ans=gate.clone()
        ans[ar,t]=v
        return ans
    m.fair_override=override
    def fwd():
        x=xy[:,:-1];y=xy[:,1:]
        with torch.autocast('cuda',torch.bfloat16):
            pred=m.predict(x)
            z=-m.target(pred,x,y)[ar,t]
        return z
    def unpack(name):
        g=np.load(p/(name+'.npz'))
        val=torch.tensor(g['weights'][padded],device='cuda')
        idx=torch.tensor(g['indices'][padded].astype(np.int64),device='cuda')
        assert val.shape==idx.shape==(len(padded),32,2)
        assert torch.allclose(val.sum(-1),torch.ones_like(val[:,:,0]),atol=2e-6)
        out=torch.zeros(len(val),32,4,device='cuda').scatter_(-1,idx,val)
        return out.view(-1,batch,32,4)
    if graph:
        v.copy_(unpack('recipient')[0])
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):ref=fwd()
        torch.cuda.current_stream().wait_stream(stream)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):result=fwd()
        g.replay()
        torch.testing.assert_close(result,ref,rtol=1e-5,atol=2e-5)
    scores={}
    for lab in meta['labels']:
        path=dst/(lab+'.npz')
        if not path.exists():
            tic=time.monotonic()
            gates=unpack(lab)
            z=torch.empty(len(docs),batch,device='cuda')
            for a in range(len(docs)):
                xy.copy_(docs[a]);t.copy_(where[a]);v.copy_(gates[a])
                if graph:
                    g.replay()
                    z[a].copy_(result)
                else:z[a].copy_(fwd())
            arr=z.flatten().cpu().numpy()[unpad].astype(np.float64)
            with open(dst/'work.tmp','wb') as f:np.savez(f,loss=arr,seconds=time.monotonic()-tic)
            (dst/'work.tmp').replace(path)
        w=np.load(path)
        a=w['loss']
        assert a.shape==(n,) and np.isfinite(a).all()
        k=dict(recipient='original',donor='foreign').get(lab)
        report=dict(nll=float(a.mean()),seconds=float(w['seconds']))
        if k:
            diff=np.abs(a-r[k])
            report.update(max_abs=float(diff.max()),mae=float(diff.mean()),n_2e5=int((diff>2e-5).sum()))
        print(lab,report,flush=True)
        if k:np.testing.assert_allclose(a,r[k],atol=2e-5,rtol=1e-5)
        scores[lab]=report
    m.fair_override=None
    save(dst/'scores.json',scores)
    seal(dst,dict(state,labels=meta['labels'],pilot=meta['pilot']))
if __name__=='__main__': replay(sys.argv[1],sys.argv[2],graph='--eager' not in sys.argv)

