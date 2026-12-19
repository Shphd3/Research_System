"""Storage-constrained simulation of 4th-loop versions. Third-loop fallback is always available."""
from measure import (OUT,torch,np,json,Path,sha,math,panel,getmodel,TokenSequences,OLD,CONTEXT,
                     document_ids_and_positions,build_attention_mask,F,token_nll,choose)
import ctypes as ct

fn=ct.CDLL(str(OUT/'online.so')).masks
fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*3
fn.restype=None
def resident(att,positions,w,cum):
    n=att.shape[-1]
    assert positions.dtype==np.int64 and att.dtype==np.float32 and att.flags.c_contiguous and positions.flags.c_contiguous
    idx=np.empty((*positions.shape,w),'int64')
    for i in range(len(att)):
        fn(n,w,cum,att[i].ctypes.data,positions[i].ctypes.data,idx[i].ctypes.data)
    return idx
def tests():
    gen=np.random.default_rng(16)
    a=gen.random((3,160,160),dtype=np.float32)
    positions=np.array([list(range(100))+list(range(60))]*3)
    for w in [16,64]:
        for cum in [0,1]:
            r=resident(a,positions,w,cum)
            for b in range(3):
                prev=set()
                for i in range(160):
                    if positions[b,i]==0:prev.clear()
                    cand=prev|{i}
                    req=set(range(i-min(w//2,positions[b,i]+1)+1,i+1))
                    score=lambda j:(float(a[b,j:i+1,j].sum(dtype=float)) if cum else float(a[b,i,j]),j)
                    prev=req|set(sorted(cand-req,key=score,reverse=True)[:w-len(req)])
                    assert set(r[b,i])==prev
@torch.inference_mode()
def run(net,alt):
    ix,pos=panel(alt)
    data=TokenSequences(str(OLD/'input/bins'),'heldout',CONTEXT).get(ix.tolist())
    l=net.layer
    output={}
    for start in range(0,len(ix),2):
        x=data[start:start+2].cuda()
        inp=x[:,:-1]
        doc,p=document_ids_and_positions(inp,net.cfg.eot_token)
        mask=build_attention_mask(doc,True)
        b=torch.arange(len(x),device='cuda')[:,None]
        j=torch.as_tensor(pos[start:start+2],dtype=torch.long,device='cuda')
        y=x[b,j+1]
        visible=mask[:,0][b,j]
        t=torch.arange(inp.shape[1],device='cuda')
        dist=j.unsqueeze(-1)-t
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            def project(h):
                n=l.ln_a(h)
                return [fn(n).float() for fn in (l.w_q,l.w_k,l.w_v)]
            h=net.states(inp,2)
            q3,k3,v3=project(h)
            h=l(h,mask)
            q4,k4,v4=project(h)
            base=h[b,j]
        def record(key,z):
            output.setdefault(key,[]).append(z.cpu().numpy())
        def score(key,a):
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                m=base+l.w_o(a)
                last=m+l.w_2(F.gelu(l.w_1(l.ln_m(m))))
                record(key,token_nll(net.head(net.ln_o(last)),y))
        def logits(q,k):
            return (q@k.transpose(1,2))/math.sqrt(k.shape[-1])
        def norm(s):
            return s.masked_fill(~visible,-torch.inf).softmax(-1)
        s=logits(q3,k3)
        oracle=choose(s,mask[:,0])
        last=torch.where(oracle,t[None,:,None],-1).amax(1)
        # Arrival to last use inclusive. A source not requested is never buffered.
        live=(last>=0).long().cumsum(1)-((last>=0).unsqueeze(1)&(last.unsqueeze(1)<t[None,:,None])).sum(-1)
        record('peak',live.amax(1))
        record('distinct',oracle.any(1).sum(1))
        assert not (live<0).any()
        assert torch.all(live>=oracle.sum(-1))
        a3=s.masked_fill(~mask[:,0],-torch.inf).softmax(-1).contiguous().cpu().numpy()
        pos_in_doc=p.long().contiguous().cpu().numpy()
        s44=logits(q4[b,j],k4)
        s43=logits(q4[b,j],k3)
        w4=norm(s44)
        score('444',w4@v4)
        def simulate(tag,selected):
            w=norm(torch.where(selected,s44,s43))
            score(tag,w@v3+(w*selected)@(v4-v3))
            score('v_'+tag,w4@v3+(w4*selected)@(v4-v3))
            record('mass_'+tag,(w4*selected).sum(-1))
            record('hit_'+tag,(selected&oracle[b,j]).sum(-1)/oracle[b,j].sum(-1))
        for size in (16,64):
            simulate('fifo'+str(size),visible&(dist<size))
            for cum in (0,1):
                ix_keep=torch.from_numpy(resident(a3,pos_in_doc,size,cum)).cuda()
                keep=torch.zeros_like(oracle).scatter_(-1,ix_keep,True)
                assert torch.equal(keep.sum(-1),(p+1).clamp_max(size))
                assert not (keep&~mask[:,0]).any()
                assert not (keep[:,1:] & ~keep[:,:-1] & (t[None,None,:]!=t[None,1:,None])).any()
                simulate(('cum' if cum else 'instant')+str(size),keep[b,j])
        if start%20==0:print(alt,start+2,flush=True)
    z={k:np.concatenate(v) for k,v in output.items()}
    assert all(np.isfinite(a).all() for a in z.values())
    check=np.load(OUT/f'verify{alt}.npz')
    for a,c in [('444','444'),('fifo16','kv16'),('fifo64','kv64'),('v_fifo16','v16'),('distinct','distinct')]:
        assert np.array_equal(z[a],check[c]),(a,c)
    target=OUT/('online%d.npz'%alt)
    assert not target.exists()
    np.savez(target,**z)
    return dict(sha=sha(target),mean_peak=float(z['peak'].mean()),min_peak=int(z['peak'].min()),max_peak=int(z['peak'].max()))
if __name__=='__main__':
    tests()
    print('independent membership tests pass',flush=True)
    net,_,h=getmodel(4)
    assert json.loads((OUT/'full.json').read_text())['weights']==h
    result={'model':h,'code':sha(Path(__file__)),'cpp':sha(Path(__file__).with_suffix('.cpp')),'panels':[run(net,t) for t in [0,1]]}
    (OUT/'online.json').write_text(json.dumps(result,indent=2))
