"""C/D replication. No teacher features or target IDs are used to choose any retained slot."""
from measure import (OUT,torch,np,json,Path,sha,math,panel,getmodel,TokenSequences,OLD,CONTEXT,
                     document_ids_and_positions,build_attention_mask,F,token_nll)
from online import resident,tests
from loop import replay

def select(offset):
    if offset in (0,7):return panel(int(offset==7))
    assert offset in (5,11)
    ix,_=panel(0)
    ix=ix//16*16+(ix+offset)%16
    rng=np.random.default_rng(6121600+offset)
    with np.load(replay/'teacher_frequency_annotations.npz') as f:
        aligned=f['aligned']
        pos=np.stack([np.sort(rng.choice(np.flatnonzero(aligned[i]),2048,replace=False)) for i in ix])
    return ix,pos

@torch.inference_mode()
def run(net,ref,offset):
    ix,pos=select(offset)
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
            ref_state=l(h,mask)[b,j]
            if start==0:torch.testing.assert_close(ref_state,net.states(inp,4)[b,j],atol=0,rtol=0)
        def score(key,a):
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                if a is None:last=ref_state
                else:
                    m=base+l.w_o(a)
                    last=m+l.w_2(F.gelu(l.w_1(l.ln_m(m))))
                output.setdefault(key,[]).append(token_nll(net.head(net.ln_o(last)),y).cpu().numpy())
        def logits(q,k):
            return (q@k.transpose(1,2))/math.sqrt(k.shape[-1])
        def norm(s):
            return s.masked_fill(~visible,-torch.inf).softmax(-1)
        a3=logits(q3,k3).masked_fill(~mask[:,0],-torch.inf).softmax(-1).contiguous().cpu().numpy()
        pos_in_doc=p.long().contiguous().cpu().numpy()
        s44=logits(q4[b,j],k4)
        s43=logits(q4[b,j],k3)
        score('reference',None)
        score('444',norm(s44)@v4)
        score('344',norm(logits(q3[b,j],k4))@v4)
        score('434',norm(s43)@v4)
        score('443',norm(s44)@v3)
        def simulate(tag,selected):
            w=norm(torch.where(selected,s44,s43))
            score(tag,w@v3+(w*selected)@(v4-v3))
        simulate('fifo16',visible&(dist<16))
        for cum in (0,1):
            ix_keep=torch.from_numpy(resident(a3,pos_in_doc,16,cum)).cuda()
            keep=torch.zeros_like(mask[:,0]).scatter_(-1,ix_keep,True)
            assert torch.equal(keep.sum(-1),(p+1).clamp_max(16))
            assert not (keep&~mask[:,0]).any()
            assert not (keep[:,1:] & ~keep[:,:-1] & (t[None,None,:]!=t[None,1:,None])).any()
            simulate('cum16' if cum else 'instant16',keep[b,j])
        if start%20==0:print(offset,start+2,flush=True)
    z={k:np.concatenate(v) for k,v in output.items()}
    assert all(np.isfinite(a).all() for a in z.values())
    prev=np.load(ref/'nll.npy',mmap_mode='r')[ix[:,None],pos]
    checks=[]
    for diff in [z['444']-z['reference'],z['reference']-prev]:
        checks.append([float(abs(diff).mean()),float(diff.mean())])
        assert checks[-1][0]<.03 and abs(checks[-1][1])<.003
    target=OUT/f'replay{offset}.npz'
    assert not target.exists()
    np.savez(target,idx=ix,pos=pos,**z)
    return dict(sha=sha(target),checks=checks)
if __name__=='__main__':
    tests()
    assert len(set(np.concatenate([select(n)[0] for n in [0,7,5,11]])))==256
    net,ref,h=getmodel(4)
    assert json.loads((OUT/'full.json').read_text())['weights']==h
    result={'model':h,'code':sha(Path(__file__)),'panels':[run(net,ref,t) for t in [5,11]]}
    (OUT/'replay.json').write_text(json.dumps(result,indent=2))
