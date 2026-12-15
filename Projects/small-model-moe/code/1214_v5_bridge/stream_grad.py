"""Native, unsigned and signed empirical source estimates on contiguous, document-bounded LM batches."""
from paired import *
from dclm import make,eos
OUT=['fn','d0','d1','d2','d3','unmarked']
def streams(limit=64,batch=8192):
    # Fixed first full rows of the original DCLM training split. No prediction crosses a document.
    x=data('train')
    z=arrays('train')
    lab=np.zeros(batch*limit*2,dtype=np.int8)+5
    lab[np.isin(x[:len(lab)],z['fn'])]=0
    dst=np.zeros_like(lab,dtype=np.int32)
    for e,d,g in zip(z['positions'],z['dist'],z['group']):
        if e>=len(lab):break
        lab[e]=1+g
        dst[e]=e-d-1
    s=0
    for t in range(limit):
        n=0;segs=[]
        while n<batch:
            if x[s]==eos or x[s+1]==eos:s+=1;continue
            m=min(128,batch-n);e=np.flatnonzero(x[s:s+m+1]==eos)
            if e.size:m=int(e[0]-1)
            assert m>0
            cat=lab[s+1:s+m+1].copy()
            at=dst[s+1:s+m+1]
            cat[(cat>0)&(cat<5)&(at<s)]=5
            segs.append((s,x[s:s+m].copy(),x[s+1:s+m+1].copy(),cat))
            n+=m;s+=m
        assert n==batch==sum(len(a) for j,a,b,c in segs)
        yield segs
def collect_weight(model,k,docs):
    # All rows are evaluated as-is with fresh initial gradients.
    modules=model.projections(k)
    agg={b:torch.zeros(m.weight.numel(),device='cuda') for b,m in zip('QKV',modules)}
    for part in parts(docs,16):
        batch=make_batch(part,PAD);ll=model.losses(batch)
        G=torch.autograd.grad(ll.sum()/len(docs),[m.weight for m in modules])
        for b,u in zip('QKV',G):agg[b].add_(u.float().flatten())
    return agg
def run(task):
    seed()
    dest=WORK/task;dest.mkdir()
    k=19
    start=time.time()
    model=FrozenLM(CONFIG,CONFIG['checkpoints']['qwen06'])
    ms=model.projections(k);W=[m.weight for m in ms]
    for w in W:w.requires_grad_(True)
    src,_=make(json.load(open(WORK/'repeated/index.json')))
    bank,_,_=records('qwen06')
    pred=[collect_weight(model,k,[x for x in src if x['split']=='hold' and x['role']=='rep' and x['group']==i]) for i in range(4)]
    pred+=[collect_weight(model,k,[x for x in bank if x['split']=='tail_eval' and x['kind']=='qa' and x['stratum']==rel]) for rel in REL]
    assert k==19 and len(pred)==8
    refs=[torch.stack([x[b] for x in pred]) for b in 'QKV'];del pred
    norms=torch.stack([x.norm(dim=1) for x in refs]).cpu().numpy()
    pred_names=['d'+str(i) for i in range(4)]+REL
    def dot(g):
        return torch.stack([x@y.float().reshape(-1) for x,y in zip(refs,g)])
    actual=[];tallies=[];lm=[];dirs=[];checks=[]
    for t,segs in enumerate(streams(256,2048)):
        z=torch.zeros(len(OUT),3,len(pred_names),device='cuda',dtype=torch.float64)
        count=np.zeros(len(OUT),int)
        total=torch.zeros(len(OUT),device='cuda',dtype=torch.float64)
        for part in parts(sorted(segs,key=lambda y:len(y[1])),8):
            ids,yy,cc=[torch.nn.utils.rnn.pad_sequence([torch.tensor(s[j].astype('int64')) for s in part],batch_first=True,padding_value=PAD if j==1 else -100).cuda() for j in [1,2,3]]
            h=model.model.model(input_ids=ids,use_cache=False).last_hidden_state
            valid=cc>=0
            label=cc[valid];target=yy[valid]
            scores=F.linear(h[valid],model.weight)
            loss=F.cross_entropy(scores,target,reduction='none')
            present=sorted(set(np.concatenate([s[3] for s in part]).tolist()))
            check=t<8
            if check:direct=torch.autograd.grad(loss.sum()/2048,W,retain_graph=True)
            pieces=[]
            for j in present:
                val=(label==j)
                count[j]+=sum(int((s[3]==j).sum()) for s in part)
                l=loss[val].sum()
                total[j]+=l.detach().double()
                grad=torch.autograd.grad(l/2048,W,retain_graph=j!=present[-1])
                if check:pieces.append(grad)
                z[j]+=dot(grad).double()
            if check:
                checks.append([float((sum(g[i] for g in pieces)-v).norm()/v.norm().clamp_min(1e-12)) for i,v in enumerate(direct)])
        assert count.sum()==2048 and torch.isfinite(z).all() and torch.isfinite(total).all()
        actual.append(z.cpu().numpy());tallies.append(count);lm.append(total.cpu().numpy())
        dirs.append([segs[0][0],segs[-1][0]+len(segs[-1][1]),len(segs)])
        if t%16==0:note('stream',t+1,sum(count),round(float(total.sum()/2048),3),count,time.time()-start)
        if t==7:
            dump(dest/'check.json',dict(maxerr=np.max(checks,axis=0).tolist(),examples=len(checks)))
            assert np.max(checks)<.0005,np.max(checks)
    for m in (1,4,16):
        stage=dest/f'B{m*2048}';stage.mkdir()
        n=len(actual)//m
        def pooled(x):
            v=np.stack(x)
            return v.reshape(n,m,*v.shape[1:]).sum(1)
        np.savez_compressed(stage/'stats.npz',dots=pooled(actual)/m,norm=norms,count=pooled(tallies),loss=pooled(lm),domains=OUT,targets=pred_names,positions=np.array(dirs).reshape(n,m,3))
        report(stage)
    dump(dest/'complete.json',dict(seconds=time.time()-start,targets=64*8192,batch=8192,source=sha(Path(__file__)),
          device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),checked=sha(dest/'B8192/stats.npz')))
def report(dest):
    a=np.load(dest/'stats.npz')
    out=[];data=[]
    for b in BLOCKS:
        i=['QKV'.index(k) for k in b]
        Z=a['dots'][:,:,i,:].sum(2)/np.sqrt((a['norm'][i]**2).sum(0))
        for t,name in enumerate(a['targets']):
            v=Z[:,:,t]
            vc=np.cov(v.T,ddof=1)
            own=t+1 if t<4 else None
            f=np.arange(6)
            tests=dict(all=f,fn=[0],unmarked=[5],marked=f[1:5],no_fn=f[1:],without_marked=[0,5])
            for j in range(4):tests['d'+str(j)]=[j+1]
            if own is not None:tests.update(other=f[(f!=own)&(f>0)&(f<5)],omit_other=[0,own,5])
            for key,idx in tests.items():
                y=v[:,idx].sum(1)
                var=y.var(ddof=1)
                count=a['count'][:,idx].sum(1)
                cov=vc[np.ix_(idx,idx)]
                assert abs(cov.sum()-var)<1e-12+1e-5*var
                out.append(dict(block=b,target=name,source=key,batches=len(y),mean=y.mean(),var=var,sd=np.sqrt(var),
                   moment2=(y*y).mean(),S=y.mean()**2/var if var else '',hits=count.sum(),zero_batches=(count==0).sum(),covar_sum=var-np.trace(cov),se=np.sqrt(var/len(y)),pos=(y>0).mean()))
                for j,w in enumerate(y):data.append(dict(block=b,target=name,source=key,batch=j,projection=w,hits=count[j]))
    fcsv(dest/'moments.csv',out)
    fcsv(dest/'per_batch.csv',data)
if __name__=='__main__':run(sys.argv[1])
