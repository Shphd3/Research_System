"""Post hoc test of a pure output-size explanation. Fixed 10% relative intervention."""
from reduce import *
def erank(C):
    s=np.linalg.eigvalsh(C);p=s[s>0]/s[s>0].sum()
    return np.exp(-p@np.log(p))
@torch.no_grad()
def get(alt,net,bank):
    idx,pos=panel(alt)
    data=TokenSequences(str(OLD/'input/bins'),'heldout',CONTEXT).get(idx.tolist())
    slots=[(t,b)for t in [1,4]for b in 'QKVO']
    vectors={};loss=np.empty((9,*pos.shape),np.float32)
    for st in range(0,64,4):
        ids=data[st:st+4].cuda()
        rows=torch.arange(4,device='cuda')[:,None];cols=torch.tensor(pos[st:st+4],device='cuda')
        y=ids[rows,cols+1]
        def record(b):
            def fn(m,x,z):
                counts[b]+=1;key=counts[b],b
                sel=z[rows,cols].flatten(0,1).float()
                cut=F.linear(x[0],bank[b,'e95'])[rows,cols].flatten(0,1).float()
                with torch.autocast('cuda',enabled=False):
                    if key not in vectors:vectors[key]=[0,0,0,0]
                    for j,val in enumerate([sel.T@sel,sel.sum(0),((sel-cut).norm(dim=-1)/sel.norm(dim=-1).clamp_min(1e-12)).sum(),(sel-cut).square().sum()]):
                        vectors[key][j]+=val.double()
            return fn
        def edit(m,x,z):
            tick[0]+=1
            if tick[0]!=t:return
            delta=z.float()-F.linear(x[0],bank[b,'e95']).float()
            change=.1*z.float().norm(dim=-1,keepdim=True)*F.normalize(delta,dim=-1)
            return (z.float()-change).to(z.dtype)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            counts=dict.fromkeys('QKVO',0)
            layers={b:getattr(net.layer,'w_'+b.lower())for b in 'QKVO'}
            for j,(t,b) in enumerate([(0,'')]+slots):
                tick=[0]
                hooks=[layers[b].register_forward_hook(edit)] if j else [l.register_forward_hook(record(w))for w,l in layers.items()]
                x=net.states(ids[:,:-1],4)
                for h in hooks:h.remove()
                loss[j,st:st+4]=token_nll(net.head(net.ln_o(x[rows,cols])),y).cpu().numpy()
        if st%16==0:print(alt,st)
    assert np.array_equal(loss[0],np.load(RUN/f'r4_p{alt}_grid.npz')['loss'][0])
    np.savez(RUN/f'phase{alt}.npz',loss=loss,idx=idx,pos=pos)
    e=Evaluation(OLD,idx,pos);d=loss[1:]-loss[0]
    val,inf=e.estimate(d,True)
    results=[]
    for (t,b),(mat,su,norm,ss) in sorted(vectors.items()):
        C=mat.cpu().numpy()/pos.size;mu=su.cpu().numpy()/pos.size
        row=dict(panel=alt,loop=t,block=b,positions=pos.size,raw_erank=erank(C),centered_erank=erank(C-np.outer(mu,mu)),mean_relative=float(norm)/pos.size,relative_rms=np.sqrt(float(ss)/np.trace(C)/pos.size))
        if (t,b) in slots:
            j=slots.index((t,b));se=1.96*d[j].mean(1).std(ddof=1)/8;gap=val[j,2]-val[j,0]
            width=1.96*np.linalg.norm(inf[j,:,2]-inf[j,:,0])*np.sqrt(64/63)
            row.update(all=float(d[j].mean()),lo=float(d[j].mean())-se,hi=float(d[j].mean())+se,same_token_gap=gap,gap_lo=gap-width,gap_hi=gap+width)
        results.append(row)
    return results
if __name__=='__main__':
    model=getmodel(4)[0];bank,_=weightbank(model,4)
    save('phase',get(0,model,bank)+get(1,model,bank))
