"""C/D follow-up. Cross the K and V rules. Decompose the log loss exactly by output bucket."""
from replay import (OUT,OLD,CONTEXT,TokenSequences,np,torch,sha,getmodel,select,Path,math,
                    F,resident,tests,json,document_ids_and_positions,build_attention_mask,token_nll)

@torch.inference_mode()
def run(net,offset):
    src=json.loads((OUT/'replay.json').read_text())['panels'][int(offset==11)]['sha']
    previous=OUT/f'replay{offset}.npz'
    assert sha(previous)==src
    old=dict(np.load(previous))
    ix,pos=select(offset)
    assert np.array_equal(ix,old['idx']) and np.array_equal(pos,old['pos'])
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
        # The target is used only in the statistics below. Eligibility for the low, unseen set
        # uses training counts and the same visible document prefix for every method.
        low_np=groups[y.cpu().numpy()]==0
        low=torch.from_numpy(low_np).cuda()
        seen=np.zeros_like(low_np)
        allow=np.ones((low_np.sum(),len(groups)),dtype=bool)
        for a,(r,u) in enumerate(np.argwhere(low_np)):
            c=pos[start+r,u]
            prefix=data[start+r,c-pos_in_doc[r,c]:c+1].numpy()
            allow[a,prefix]=False
            seen[r,u]=not allow[a,int(data[start+r,c+1])]
        new_mask=torch.from_numpy(allow[:,ids]).cuda()
        seen=torch.from_numpy(seen).cuda()
        assert torch.equal(seen,low & ((inp[:,None,:]==y[:,:,None]) & visible).any(-1))
        record('low',low);record('seen',seen)
        for ki,km in enumerate(keep):
            w=torch.where(km,s44,s43).masked_fill(~visible,-torch.inf).softmax(-1)
            for vi,vm in enumerate(keep):
                tag='ic'[ki]+'ic'[vi]
                a=w@v3+(w*vm)@(v4-v3)
                with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                    m=base+l.w_o(a)
                    last=m+l.w_2(F.gelu(l.w_1(l.ln_m(m))))
                    pred=net.head(net.ln_o(last))
                ll=token_nll(pred,y)
                record(tag,ll)
                if ki==vi:
                    assert np.array_equal(ll.cpu().numpy(),old[['instant16','cum16'][ki]][start:start+2])
                z=pred[low].float()
                norm=z.logsumexp(-1)
                correct=z.gather(-1,y[low][:,None]).squeeze(-1)
                torch.testing.assert_close(norm-correct,ll[low],atol=5e-6,rtol=2e-6)
                zlow=z.index_select(-1,id_gpu)
                for bucket,score in [('low',zlow),('new',zlow.masked_fill(~new_mask,-torch.inf))]:
                    ln=score.logsumexp(-1)
                    mass=norm-ln
                    assert (mass>=-1e-5).all() and mass.isfinite().all()
                    value=torch.zeros_like(ll)
                    value[low]=mass
                    record(tag+'_'+bucket,value)
                    if start==0:
                        rows=torch.where(~seen[low])[0][:4]
                        ycol=torch.searchsorted(id_gpu,y[low][rows])
                        torch.testing.assert_close(-score[rows].double().log_softmax(-1).gather(1,ycol[:,None]).flatten(),
                            (ll[low][rows]-mass[rows]).double(),atol=6e-6,rtol=2e-6)
                del z,pred
        if start%20==0:print(offset,start+2,flush=True)
    z={k:np.concatenate(v) for k,v in outputs.items()}
    assert all(np.isfinite(a).all() for a in z.values())
    target=OUT/f'mass{offset}.npz'
    assert not target.exists()
    np.savez(target,**z)
    return dict(sha=sha(target),source=src,low_count=int(z['low'].sum()),low_seen=int(z['seen'].sum()),low_vocab=len(ids))
if __name__=='__main__':
    tests()
    net,ref,h=getmodel(4)
    assert json.loads((OUT/'replay.json').read_text())['model']==h
    result={'model':h,'code':sha(Path(__file__)),'panels':[run(net,t) for t in (5,11)]}
    (OUT/'mass.json').write_text(json.dumps(result,indent=2))
