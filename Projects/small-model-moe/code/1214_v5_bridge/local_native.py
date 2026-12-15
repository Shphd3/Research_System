"""V5 position score and value contrast at the answer query. Compare with full native derivatives."""
from paired import *
from collections import defaultdict
class Sites:
    def __init__(self,rows,mode='full'):
        self.rows=rows;self.mode=mode
    def apply(self,q,k,v,native,scale):
        n,h,w,_=q.shape
        a=torch.arange(n,device='cuda')
        fields=lambda name:torch.as_tensor([r[name] for r in self.rows],device='cuda')
        t=fields('query');u=torch.as_tensor([r['evidence'][0] for r in self.rows],device='cuda')
        j=torch.as_tensor([r['distractor'][0] for r in self.rows],device='cuda')
        visible=torch.arange(w,device='cuda')[None]<=t[:,None]
        mask=torch.zeros_like(visible)
        sel=torch.arange(w,device='cuda')[None]
        one=sel==u[:,None];other=sel==j[:,None]
        rand=torch.zeros_like(visible)
        for i,r in enumerate(self.rows):
            positive=set(r['evidence']+r['distractor'])
            mask[i,list(positive)]=True
            if self.mode=='random':
                pool=np.array(sorted(set(range(r['query']))-positive))
                take=np.random.default_rng(91500+r['line']).choice(pool,len(positive),replace=False)
                rand[i,take]=True
        if k.size(1)<h:k=k.repeat_interleave(h//k.size(1),1)
        if v.size(1)<h:v=v.repeat_interleave(h//v.size(1),1)
        V=v.float()
        raw=(q[a,:,t].float()[:,:,None]*k.float()).sum(-1)*scale
        self.diff=raw[a,:,u]-raw[a,:,j]
        self.ve=V[a,:,u];self.vd=V[a,:,j]
        if self.mode=='two':visible=one|other
        if self.mode=='spans':visible=mask
        if self.mode=='remove':visible=visible & ~mask
        if self.mode=='random':visible=visible & ~rand
        prob=raw.masked_fill(~visible[:,None,:],-torch.inf).softmax(-1)
        self.pe=prob[a,:,u];self.pd=prob[a,:,j];self.mass=(prob*mask[:,None]).sum(-1)
        self.original=native;self.t=t
        summary=prob[:,:,None]@V
        self.val=summary.squeeze(-2)
        if self.mode=='native':return native
        orig=native.transpose(1,2).clone()
        orig[a,t]=self.val.to(orig.dtype)
        return orig.transpose(1,2).contiguous()
def read(e,jj,p,mode):
    s=Sites([e.rows[a] for a in jj],mode)
    with e.ref.attention(e.k,s):
        h,ix,a,n=e.hidden(jj if len(p['Q'])==1 else jj[:,None],p)
    hid=e.net.norm(h[torch.arange(len(jj),device='cuda'),e.qpos[ix]])
    logits=F.linear(hid,e.weight).float()
    r=torch.arange(len(jj),device='cuda')
    gap=logits[r,e.y[ix]]-logits[r,e.yn[ix]]
    loss=F.cross_entropy(logits,e.y[ix],reduction='none')
    return s,gap,loss
def makebasis(e,dirs,idx,z):
    bases={};audit={};chunk=4 if e.name=='qwen8' else 8
    for src in ['copy','qa']:
        jj=idx[src];out=e.empty(n=8);coeff={}
        for b in 'QKV':
            M=z[b][np.ix_(jj,jj)]
            eig,ev=np.linalg.eigh(M.astype(float));assert eig[-8]>0
            coeff[b]=torch.as_tensor((ev[:,-8:]/np.sqrt(eig[-8:])[None]).T,dtype=torch.float32,device='cuda')
        for t in range(0,128,chunk):
            _,g=e.lossgrad(jj[t:t+chunk,None],e.empty(n=chunk))
            for b in 'QKV':out[b].addmm_(coeff[b][:,t:t+chunk],g[b])
            del g
        for b,u in out.items():
            err=float((u@u.T-torch.eye(8,device='cuda')).abs().max())
            audit[src+'_'+b]=err
            assert err<.005,(src,b,err)
        bases[src]=out
    dump(dirs/'basis.json',audit)
    return bases
def measured(e,jj,bases):
    p={b:x.requires_grad_() for b,x in e.empty(n=len(jj)).items()}
    site,gap,ce=read(e,jj,p,'full')
    w=torch.autograd.grad(gap.sum(),site.val,retain_graph=True)[0].float().detach()
    ve=site.ve;vd=site.vd
    # Direct contrast under a frozen linear readout; no post-attention gradients flow into the adjoint.
    m=site.diff
    content=(w*(ve-vd)).sum(-1)
    pm=site.pe;pd=site.pd
    dlogit=.5*(pm*((ve-site.val)*w).sum(-1)-pd*((vd-site.val)*w).sum(-1))
    vfocus=(w*(pm.detach()[:,:,None]*ve+pd.detach()[:,:,None]*vd)).sum(-1)
    local=(m*dlogit.detach()+vfocus).sum()
    def grad(v,retain=True):return torch.autograd.grad(v,list(p.values()),retain_graph=retain)
    # Fitted rank-8 bases from the very same E01 NLL rows. Do not concatenate these heterogeneous units.
    signal=grad((m+content).mean(-1).sum())
    direct=grad(local)
    total=grad(gap.sum(),False)
    out={}
    for i,b in enumerate('QKV'):
        x=signal[i];g=total[i];z=direct[i]
        out[b+'_mag']=x.square().sum(-1)
        out[b+'_dot']=(g*z).sum(-1)
        out[b+'_whole']=g.square().sum(-1);out[b+'_two']=z.square().sum(-1)
        for src,U in bases.items():
            for kind,raw in [('local',x),('read',z),('whole',g)]:
                out[b+'_'+src+'_'+kind]=(raw@U[b].T).square().sum(-1)
    return dict(**out,m=m.mean(-1),mpos=(m>0).float().mean(-1),v=content.mean(-1),dm=dlogit.sum(-1),
                mass=site.mass.mean(-1),pa=pm.mean(-1),pb=pd.mean(-1),softpair=m.sigmoid().mean(-1),
                full_gap=gap,full_nll=ce)
@torch.no_grad()
def intervene(e,jj):
    out={}
    for mode in ('native','two','spans','remove','random'):
        site,gap,loss=read(e,jj,e.empty(),mode)
        out[mode+'_gap']=gap;out[mode+'_nll']=loss
    return {k:v.float().cpu().numpy() for k,v in out.items()}
def collect(name,folder):
    seed(1214);rows,idx,tab=flowset(name,False)
    model=FrozenLM(CONFIG,CONFIG['checkpoints'][name])
    for k in CONFIG['checkpoints'][name]['layers']:
        start=time.time();dest=WORK/folder/name/f'L{k}';dest.mkdir(parents=True)
        e=Native(name,k,rows,model)
        G=dict(np.load(WORK/'static2'/name/f'L{k}'/'grams.npz'))
        bases=makebasis(e,dest,idx,G)
        note('basis',name,k)
        values=[]
        for jj in parts(idx['test'],2 if name=='qwen8' else 8):
            ans=measured(e,jj,bases)
            line={b:y.detach().float().cpu().numpy() for b,y in ans.items()}
            del ans
            line.update(intervene(e,jj))
            for t,j in enumerate(jj):
                r=rows[j]
                vals={l:y[t] for l,y in line.items()}
                values.append(dict(model=name,layer=k,line=r['line'],group=r['group'],order=r['order'],relation=r['stratum'],**vals))
        fcsv(dest/'local.csv',values)
        err=np.array([abs(x['full_nll']-x['native_nll']) for x in values])
        assert err.mean()<(.05 if name=='qwen8' else .0002),err.mean()
        assert np.isfinite(np.array([u['V_mag'] for u in values])).all()
        dump(dest/'complete.json',dict(n=len(values),max_abs=float(err.max()),mean_abs=float(err.mean()),code=sha(Path(__file__)),device=torch.cuda.get_device_name(),
               peak=torch.cuda.max_memory_allocated(),wall=time.time()-start))
        note(name,k,'done',err.mean(),time.time()-start)
        del e,bases;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':collect(sys.argv[1],sys.argv[2])
