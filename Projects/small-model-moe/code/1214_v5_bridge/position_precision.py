"""A second implementation of the position derivative. Keep the low-precision prefix constant."""
from local_native import *
class Differential:
    def __init__(self,rows,shift,only=False):
        self.rows=rows;self.shift=shift;self.only=only
    def apply(self,q,k,v,native,scale):
        ar=torch.arange(len(self.rows),device='cuda')
        n,h,w,r=q.shape
        t,c,d=torch.as_tensor([[x['query'],x['evidence'][0],x['distractor'][0]] for x in self.rows],device='cuda').T
        vv=v.repeat_interleave(h//v.size(1),1).float()
        kk=k.repeat_interleave(h//k.size(1),1).float()
        att=(q[ar,:,t].float().unsqueeze(-2)*kk).sum(-1)*scale
        places=torch.arange(w,device='cuda')[None,:]
        dir=((places==c[:,None]).float()-(places==d[:,None]).float())*.5
        mask=dir!=0 if self.only else places<=t[:,None]
        wgt=(att+dir[:,None]*self.shift[:,None,None]).masked_fill(~mask[:,None],-torch.inf).softmax(-1)
        val=(wgt[:,:,None]@vv).squeeze(-2)
        self.val=val
        self.jac=.5*(wgt[ar,:,c,None]*(vv[ar,:,c]-val)-wgt[ar,:,d,None]*(vv[ar,:,d]-val))
        out=native.clone().transpose(1,2)
        out[ar,t]=val.to(native.dtype)
        return out.transpose(1,2).contiguous()
def probe(e,jj,shift,grad=False,only=False):
    x=torch.full((len(jj),),float(shift),device='cuda',requires_grad=grad)
    site=Differential([e.rows[t] for t in jj],x,only)
    with torch.set_grad_enabled(grad),e.ref.attention(e.k,site):
        h,ix,a,n=e.hidden(jj,e.empty())
        ar=torch.arange(len(jj),device='cuda')
        f=e.net.norm(h[ar,e.qpos[ix]])
        l=F.linear(f,e.weight).float()
        gap=l[ar,e.y[ix]]-l[ar,e.yn[ix]]
        ans=dict(gap=gap,nll=F.cross_entropy(l,e.y[ix],reduction='none'))
        if grad:
            ag,dv=torch.autograd.grad(gap.sum(),[x,site.val])
            ans.update(auto=ag,manual=(site.jac*dv).sum((1,2)))
    return {k:v.detach().cpu().numpy().astype(float) for k,v in ans.items()}
def run(tag):
    seed();torch.set_float32_matmul_precision('highest')
    rows,idx,tab=flowset('qwen8',False)
    model=FrozenLM(CONFIG,CONFIG['checkpoints']['qwen8'])
    result=[];summary=[]
    out=WORK/tag;out.mkdir()
    for k in (28,24):
        e=Native('qwen8',k,rows,model)
        # When called in decreasing order, the input through k-1 stays BF16.
        assert e.cache.dtype==torch.bfloat16
        for p in ('bf','fp'):
            if p=='fp':
                for b in e.blocks[k:]:b.float()
                e.cache=e.cache.float()
                e.pe=[x.float() for x in e.pe]
                e.weight=e.weight.float();e.net.norm.float()
            else:
                # Second layer must also replay an untouched bf16 suffix.
                assert all(next(b.parameters()).dtype==torch.bfloat16 for b in e.blocks[k:])
            vals=[]
            for jj in parts(idx['test'],4):
                zero=probe(e,jj,0,True)
                pos=probe(e,jj,.05);neg=probe(e,jj,-.05);two=probe(e,jj,0,False,True)
                for i,j in enumerate(jj):
                    vals.append(dict(layer=k,precision=p,line=rows[j]['line'],auto=zero['auto'][i],manual=zero['manual'][i],
                          finite=(pos['gap'][i]-neg['gap'][i])/.1,nll=zero['nll'][i],gold=two['nll'][i]))
            result+=vals
            x={t:np.array([r[t] for r in vals]) for t in ['auto','manual','finite','nll','gold']}
            rec=dict(layer=k,precision=p,relative=np.linalg.norm(x['auto']-x['manual'])/np.linalg.norm(x['auto']),
                 fd_corr=np.corrcoef(x['manual'],x['finite'])[0,1],mae=abs(x['manual']-x['finite']).mean(),
                 base=x['nll'].mean(),gold=x['gold'].mean(),delta=(x['gold']-x['nll']).mean())
            summary.append(rec)
            note(rec)
        for block in e.blocks[k:]:block.bfloat16()
        e.net.norm.bfloat16()
        del e;gc.collect();torch.cuda.empty_cache()
    fcsv(out/'diff.csv',result);fcsv(out/'summary.csv',summary)
    dump(out/'verified.json',dict(code=sha(Path(__file__)),gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),
           agrees=all(v['relative']<.001 and (v['precision']=='bf' or v['fd_corr']>.95) for v in summary)))
if __name__=='__main__':run(sys.argv[1])
