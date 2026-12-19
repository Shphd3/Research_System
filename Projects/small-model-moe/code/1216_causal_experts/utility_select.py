"""Select SAE features by held-out predicted benefit of their contribution to the next-token loss."""
from sae_nesting import *

def direction(m,x,y):
    with torch.autocast('cuda',torch.bfloat16):
        _,p,t=m.traces(x)
        _,post,_=m.target(p,x,y,details=True)
    g=t['r'].repeat_interleave(m.study_group_dim,-1)
    # Loss increase for deletion of a positive component at actual state u.
    credit=(m.study_u[y]-p[0].exp()@m.study_u)*g*post[:,:,:1]
    return t['u'],credit

@torch.no_grad()
def collect(m,dev):
    uv=[];dq=[]
    for offset in range(0,len(dev),32):
        rows=torch.tensor(dev[offset:offset+32].astype('int64'),device=m.study_u.device)
        u,g=direction(m,rows[:,:-1],rows[:,1:])
        uv.append(u)
        dq.append(g)
    return torch.cat(uv).flatten(0,1),torch.cat(dq).flatten(0,1)

@torch.no_grad()
def select(a,u,credit,candidates,span=256):
    dev=u.device;dim=a.width
    parents=torch.full((dim,),-1,dtype=torch.long,device=dev)
    for q in candidates:parents[q['child']]=q['parent']
    sz=(len(u)//span,dim)
    sums=torch.zeros(*sz,dtype=torch.float64,device=dev)
    counts=torch.zeros(*sz,dtype=torch.long,device=dev)
    chunk=8192
    for offset in range(0,len(u),chunk):
        us=u[offset:offset+chunk];cr=credit[offset:offset+chunk]
        idx,val=a.encode(us)
        mask=torch.zeros(len(us),dim,device=dev,dtype=torch.bool).scatter_(1,idx,val>0)
        par=parents[idx]
        active=(val>0)&(par>=0)&mask.gather(1,par.clamp_min(0))
        est=(cr@a.decoder.T).gather(1,idx)*val
        bins=idx+dim*(torch.arange(offset,offset+len(us),device=dev)//span)[:,None]
        counts.view(-1).scatter_add_(0,bins.flatten(),active.long().flatten())
        sums.view(-1).scatter_add_(0,bins.flatten(),(est*active).double().flatten())
    counts,sums=counts.cpu().numpy(),sums.cpu().numpy()
    scores=[]
    for q in candidates:
        if q['gain']<.03:continue
        c=q['child'];use=counts[:,c]>0
        if use.sum()<100:continue
        ave=sums[use,c]/counts[use,c];evenodd=np.flatnonzero(use)%2
        assert set(evenodd)=={0,1}
        values=[float(np.mean(ave[evenodd==t])) for t in range(2)]
        scores.append(dict(**q,joint_docs=int(use.sum()),credit_0=values[0],credit_1=values[1],
                           credit_min=min(values),positive=min(values)>0))
    return sorted(scores,key=lambda r:(-r['credit_min'],r['child']))

def run(src,tag):
    init=ROOT/src;out=ROOT/tag;out.mkdir()
    verify(init);verify(ROOT/'text')
    dev=np.load(ROOT/'text/dev.npy')
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    shutil.copy(HERE/'utility_select.py',out)
    for lm in SEEDS:
        m=restore(BASE/f's{lm}_{ARM}')
        u,g=collect(m,dev)
        for s in SAES:
            case=f'l{lm}s{s}'
            a=load_one(init/case)
            choices=json.load(open(init/case/'selection.json'))
            ranked=select(a,u,g,choices)
            print(case,len(ranked),sum(c['positive'] for c in ranked),[round(x['credit_min'],4) for x in ranked[:4]],flush=True)
            save(out/(case+'.json'),ranked)
        del u,g,m
    seal(out,dict(data=sha(ROOT/'text/dev.npy'),partition='dev',source=sha(init/'manifest.json'),selection='top16 by child credit'))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])

