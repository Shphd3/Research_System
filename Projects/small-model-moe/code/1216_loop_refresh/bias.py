"""Predict low-bucket mass on all prefixes and check both original predictions."""
from replay import (OUT,OLD,CONTEXT,TokenSequences,np,torch,sha,getmodel,select,Path,math,
                    F,resident,tests,json,document_ids_and_positions,build_attention_mask,token_nll)

@torch.inference_mode()
def run(net,offset):
    i=(0,7,5,11).index(offset)
    previous=OUT/(f'online{i}.npz' if i<2 else f'replay{offset}.npz')
    receipt='online' if i<2 else 'replay'
    assert sha(previous)==json.loads((OUT/(receipt+'.json')).read_text())['panels'][i%2]['sha']
    old=dict(np.load(previous))
    ix,pos=select(offset)
    data=TokenSequences(str(OLD/'input/bins'),'heldout',CONTEXT).get(ix.tolist())
    groups=np.load(OLD/'input/bins/target_groups.npy')
    ids=np.flatnonzero(groups==0)
    id_gpu=torch.as_tensor(ids,device='cuda')
    outputs={};l=net.layer
    for start in range(0,len(ix),2):
        x=data[start:start+2].cuda()
        inp=x[:,:-1]
        doc,p=document_ids_and_positions(inp,net.cfg.eot_token)
        mask=build_attention_mask(doc,True)
        b=torch.arange(len(x),device='cuda')[:,None]
        j=torch.as_tensor(pos[start:start+2],dtype=torch.long,device='cuda')
        y=x[b,j+1]
        visible=mask[:,0][b,j]
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            def project(h):
                n=l.ln_a(h)
                return [fn(n).float() for fn in (l.w_q,l.w_k,l.w_v)]
            h=net.states(inp,2)
            q3,k3,v3=project(h)
            h=l(h,mask)
            q4,k4,v4=project(h)
            base=h[b,j]
        def logits(q,k):return (q@k.transpose(1,2))/math.sqrt(k.shape[-1])
        a3=logits(q3,k3).masked_fill(~mask[:,0],-torch.inf).softmax(-1).contiguous().cpu().numpy()
        pos_in_doc=p.long().contiguous().cpu().numpy()
        s44=logits(q4[b,j],k4); s43=logits(q4[b,j],k3)
        keep=[]
        for cum in (0,1):
            idx=torch.from_numpy(resident(a3,pos_in_doc,16,cum)).cuda()
            sel=torch.zeros_like(mask[:,0]).scatter_(-1,idx,True)
            assert torch.equal(sel.sum(-1),(p+1).clamp_max(16)) and not (sel&~mask[:,0]).any()
            keep.append(sel[b,j])
        def record(name,z): outputs.setdefault(name,[]).append(z.cpu().numpy())
        record("is_low",torch.as_tensor(groups[y.cpu().numpy()]==0))
        for ki,km in enumerate(keep):
            w=torch.where(km,s44,s43).masked_fill(~visible,-torch.inf).softmax(-1)
            a=w@v3+(w*km)@(v4-v3)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                m=base+l.w_o(a)
                last=m+l.w_2(F.gelu(l.w_1(l.ln_m(m))))
                pred=net.head(net.ln_o(last))
            ll=token_nll(pred,y)
            tag=['instant16','cum16'][ki]
            assert np.array_equal(ll.cpu().numpy(),old[tag][start:start+2])
            record(tag,ll)
            logits32=pred.float()
            lp=logits32.index_select(-1,id_gpu).logsumexp(-1)-logits32.logsumexp(-1)
            assert (lp<0).all()
            record(tag+'_lp',lp)
            if start==0:
                check=pred[0,:8].double().softmax(-1).index_select(-1,id_gpu).sum(-1).log()
                torch.testing.assert_close(check,lp[0,:8].double(),atol=6e-6,rtol=2e-6)
            del logits32,pred
        if start%20==0:print(offset,start+2,flush=True)
    z={k:np.concatenate(v) for k,v in outputs.items()}
    assert all(np.isfinite(a).all() for a in z.values())
    if i>=2:
        k=z['is_low']; m=dict(np.load(OUT/f'mass{offset}.npz'))
        assert np.array_equal(k,m['low'])
        for name,o in [('cum16','cc'),('instant16','ii')]:
            np.testing.assert_allclose(z[name+'_lp'][k],-m[o+'_low'][k],rtol=1e-5,atol=1e-5)
    target=OUT/f'bias{offset}.npz'
    assert not target.exists()
    np.savez(target,**z)
    return dict(sha=sha(target),source=sha(previous))
if __name__=='__main__':
    tests()
    net,ref,h=getmodel(4)
    assert json.loads((OUT/'replay.json').read_text())['model']==h
    result={'model':h,'code':sha(Path(__file__)),'panels':[run(net,t) for t in (0,7,5,11)]}
    (OUT/'bias.json').write_text(json.dumps(result,indent=2))
