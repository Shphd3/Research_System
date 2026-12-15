"""Nonlinear, fixed-snapshot replay. The 8-row outside sub-batches exactly average to the empirical source."""
from replay import *
def run(name):
    seed();d=WORK/name;d.mkdir();beg=time.time()
    rows,idx,_=flowset('qwen06',extra=False)
    e=Native('qwen06',19,rows)
    smoke=e.smoke([0,33,333,379,656,683]);dump(d/'smoke.json',smoke);assert smoke['passed']
    targets={j:e.grad(idx['train_'+j]) for j in REL}
    label=[];entries=[];outraw=[]
    for r,target in enumerate(REL):
        ii=idx['test_'+target]
        base=e.eval(ii,e.empty('QKV'))[0][0].astype(float)
        gt=targets[target];hold=e.grad(ii)
        for at,src in enumerate(['other','qa','copy']):
            pop=np.concatenate([idx['train_'+i] for i in REL if i!=target]) if src=='other' else idx[src]
            batches=np.random.default_rng(61214+at+11*r).permutation(pop).reshape(-1,8)
            gradients=[e.grad(j) for j in batches]
            G={b:torch.stack([z[b] for z in gradients]) for b in 'QKV'}
            mu={b:v.mean(0) for b,v in G.items()}
            bars=e.grad(pop)
            err={b:float((mu[b]-v).norm()/v.norm()) for b,v in bars.items()}
            assert max(err.values())<.001,err
            dump(d/f'{target}-{src}.json',dict(seed=61214+at+11*r,batches=batches.tolist(),initial_nll=base.tolist(),balanced=err))
            # Each arm: cut, exactly constant mean, then each empirical mini-batch.
            comp={b:.5*(torch.cat([torch.zeros_like(v[:1]),mu[b][None],v],0)+gt[b]) for b,v in G.items()}
            for block in BLOCKS:
                lin=dot(move(comp,block),move(hold,block)).cpu().numpy()
                length=dot(move(comp,block),move(comp,block)).sqrt().cpu().numpy()
                for eta in [.00005,.0001,.0002,.0004,.0008]:
                    par={b:-eta*comp[b] for b in block}
                    res=e.eval(ii,par,4)[0].astype(float)
                    cut,mean=res[:2];full=res[2:].mean(0)
                    key=dict(source=src,target=target,block=block,eta=eta)
                    boot=np.random.default_rng(1523).multinomial(10,[.1]*10,2000)/10
                    groups=sorted({rows[j]['group'] for j in ii})
                    op=np.array([[float(rows[i]['group']==g)/4 for i in ii] for g in groups])
                    ci={}
                    for n,v in [('noise',full-mean),('lost',cut-mean),('net',full-cut)]:
                        ci[n]=v.mean();ci[n+'_lo'],ci[n+'_hi']=np.quantile(boot@(op@v),[.025,.975])
                    label.append(dict(**key,batches=len(batches),base=base.mean(),full=full.mean(),mean=mean.mean(),cut=cut.mean(),
                          lin_out=eta*(lin[1]-lin[0]),out_batch_sd=eta*lin[2:].std(ddof=1),
                          in_prediction=eta*lin[0],norm=eta*length[1],**ci))
                    entries.append([target,src,block,str(eta)])
                    outraw.append(np.vstack([res,np.full((16-len(batches),40),np.nan)]))
            note(target,src,'cuts done',round(time.time()-beg,1))
    fcsv(d/'interventions.csv',label)
    np.savez_compressed(d/'raw.npz',key=np.array(entries),loss=np.stack(outraw))
    dump(d/'complete.json',dict(seconds=time.time()-beg,conditions=len(label),sha=sha(Path(__file__)),raw=sha(d/'raw.npz')))
if __name__=='__main__':run(sys.argv[1])
