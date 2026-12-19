"""Independent explicit softmax and post-hoc controls, keeping the prefix causal."""
from measure import (OUT,torch,np,json,Path,sha,math,panel,getmodel,TokenSequences,OLD,CONTEXT,
                     document_ids_and_positions,build_attention_mask,F,token_nll,choose,SEED)

@torch.inference_mode()
def verify(model,alt):
    ix,pos=panel(alt)
    torch.manual_seed(SEED+alt)
    orig=np.load(OUT/('panel%d.npz'%alt))
    assert np.array_equal(ix,orig['idx']) and np.array_equal(pos,orig['pos'])
    data=TokenSequences(str(OLD/'input/bins'),'heldout',CONTEXT).get(ix.tolist())
    l=model.layer
    out={}
    for start in range(0,len(ix),2):
        x=data[start:start+2].cuda()
        inp=x[:,:-1]
        doc,p=document_ids_and_positions(inp,model.cfg.eot_token)
        mask=build_attention_mask(doc,True)
        b=torch.arange(len(x),device='cuda')[:,None]
        j=torch.as_tensor(pos[start:start+2],dtype=torch.long,device='cuda')
        y=x[b,j+1]
        visible=mask[:,0][b,j]
        dist=j.unsqueeze(-1)-torch.arange(inp.shape[1],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            h=model.states(inp,2)
            def project(h):
                n=l.ln_a(h)
                return [fn(n).float() for fn in [l.w_q,l.w_k,l.w_v]]
            q3,k3,v3=project(h)
            h=l(h,mask)
            q4,k4,v4=project(h)
            base=h[b,j]
        def record(key,z):
            out.setdefault(key,[]).append(z.cpu().numpy())
        def score(key,a):
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                m=base+l.w_o(a)
                last=m+l.w_2(F.gelu(l.w_1(l.ln_m(m))))
                record(key,token_nll(model.head(model.ln_o(last)),y))
        def logits(q,k):
            return (q@k.transpose(1,2))/math.sqrt(k.shape[-1])
        def norm(s):
            return s.masked_fill(~visible,-torch.inf).softmax(-1)
        s3=logits(q3,k3)
        full=choose(s3,mask[:,0])
        record('distinct',full.any(1).sum(-1))
        record('distinct_past',full.tril(-1).any(1).sum(-1))
        record('fresh_requests',full.sum((1,2)))
        prev=s3.masked_fill(~mask[:,0],-torch.inf).softmax(-1)
        # Accumulate only prior query rows, excluding the present query.
        accum=F.pad(prev[:,:-1].cumsum(1),(0,0,1,0))[b,j]
        pop=accum.masked_fill(~visible,-torch.inf).flip(-1).argsort(dim=-1,descending=True,stable=True)[:,:,:16]
        common=torch.zeros_like(visible).scatter_(-1,inp.shape[1]-1-pop,True)&visible
        assert torch.equal(common.sum(-1),visible.sum(-1).clamp_max(16))
        lag=choose(logits(q3[b,j-(p[b,j]>0).long()],k3),visible)
        pick=full[b,j]
        s44=logits(q4[b,j],k4)
        s43=logits(q4[b,j],k3)
        w=norm(s44)
        a=w@v3
        delta=v4-v3
        score('444',w@v4)
        score('344',norm(logits(q3[b,j],k4))@v4)
        score('434',norm(s43)@v4)
        score('443',a)
        score('433',norm(s43)@v3)
        candidates={'v1':dist==0,'v16':(dist<16)&visible,'v64':(dist<64)&visible,'top3':pick,
                    'top4':choose(s44,visible),'popular':common,'lag':lag}
        for r in range(4):
            candidates['rand'+str(r)]=choose(torch.rand(visible.shape,device='cuda'),visible)
        for key,selected in candidates.items():
            score(key,a+(w*selected)@delta)
            record('mass_'+key,(w*selected).sum(-1))
            record('overlap_'+key,(pick&selected).sum(-1)/pick.sum(-1))
        for key,selected in [('top3_kv',pick),('kv16',candidates['v16']),('kv64',candidates['v64']),('top3_oldk',pick)]:
            psel=norm(s43 if key=='top3_oldk' else torch.where(selected,s44,s43))
            score(key,psel@v3+(psel*selected)@delta)
        if start%20==0:print(alt,start+2,flush=True)
    z={k:np.concatenate(v) for k,v in out.items()}
    assert all(np.isfinite(v).all() for v in z.values())
    checks={k:float((z[k]-z['444']-orig[k]+orig['444']).mean(dtype=float)) for k in z if k in orig and not k.startswith('mass')}
    for k in ('top3','v16','rand0'):
        md=float(np.mean(np.abs(z['mass_'+k]-orig['mass_'+k])))
        print(k,'attention mass MAE',md)
        assert md<.0001
    print('independent minus primary effects',checks,flush=True)
    target=OUT/('verify%d.npz'%alt)
    assert not target.exists()
    np.savez(target,**z)
    return dict(effects_check=checks,sha=sha(target),raw_sha=sha(OUT/('panel%d.npz'%alt)))

if __name__=='__main__':
    net,ref,h=getmodel(4)
    assert json.loads((OUT/'full.json').read_text())['weights']==h
    result={'model':h,'code':sha(Path(__file__)),'panels':[verify(net,t) for t in [0,1]]}
    (OUT/'verify.json').write_text(json.dumps(result,indent=2))
