"""One intervention versus skip. No base parameters ever mutated. Tensor indices in both paths match."""
from paired import *
from datetime import datetime,timezone
def dot(x,y):return sum((x[b]*y[b]).sum(-1) for b in x)
def dif(x):return {b:v[1:]-v[:1] for b,v in x.items()}
def add(x,y,alpha):return {b:t+alpha*y[b] for b,t in x.items()}
def concat(x):return torch.cat(list(x.values()),dim=1)
def move(x,blocks):return {b:x[b] for b in blocks}
def initwrite(grad,b,dist):
    # Four written copies and the skipped path at index zero.
    v=move(grad,b)
    f=-dist/dot(v,v).sqrt()
    return {z:torch.cat((torch.zeros_like(y[:1]),f[:,None]*y)) for z,y in v.items()}
def grams_for(e,ii):
    # One example per derivative, no centering.
    out={k:torch.empty(len(ii),n,dtype=torch.float32,device='cuda') for k,n in e.dims.items()}
    chunk=4 if e.name=='qwen8' else 8
    for u in range(0,len(ii),chunk):
        s=ii[u:u+chunk]
        _,gs=e.lossgrad(s[:,None],e.empty('QKV',len(s)))
        for b in gs:out[b][u:u+len(s)]=gs[b]
    return out
def basis(g,blocks):
    # Inner products in the ambient parameter metric. No common whitening before EVD.
    h=sum(g[b]@g[b].T for b in blocks)
    a,u=torch.linalg.eigh(h.double())
    assert a[-8]>1e-8*a[-1]
    w=(u[:,-8:]/torch.sqrt(a[-8:])[None,:]).T.float()
    res={b:w@g[b] for b in blocks}
    err=(sum(z@z.T for z in res.values())-torch.eye(8,device='cuda')).abs().max()
    assert float(err)<.001,err
    return res

def projection(x,U):
    wx=sum(x[b]@U[b].T for b in x)
    return {b:wx@U[b] for b in x}
def calibration(e,idx,source,b,U,origin):
    # Estimate directional curvature on the full public fit, not from the future trajectory.
    # The average retained coefficient from +/- projected displacements is insensitive to the mean public gradient.
    normamp=e.norm*.0001
    c=projection(origin,U)
    f={k:origin[k]-c[k] for k in c}
    rows=[]
    for k,r in [('parallel',c),('orth',f),('total',origin)]:
        n=dot(r,r).sqrt()
        v={b:z/n[:,None]*normamp for b,z in r.items()}
        pp={b:torch.cat((z,-z)) for b,z in v.items()}
        graph=idx[source][:128]
        # Query each arm with the same diagnostics.
        scores=e.eval(graph,pp,8 if e.name=='qwen8' else 12)[0]
        base=e.eval(graph,e.empty(b),24)[0]
        hess=(scores[:4].astype(float)+scores[4:].astype(float)-2*base)/normamp**2
        for j,key in enumerate(REL):rows.append(dict(relation=key,space=k,share=float(n[j]**2/dot(origin,origin)[j]),radius=normamp,curvature_mean=hess[j].mean(),curvature_se=hess[j].std(ddof=1)/len(graph)**.5))
    return rows
def accepted_points(steps):return [v for v in POINTS if v<=steps]
def run_path(e,idx,grad,block,source,eta,s,steps,U,dest,adam=False):
    written=initwrite(grad,block,e.norm*.0001)
    par={k:v.clone() for k,v in written.items()}
    origin=dif(written);parallel=projection(origin,U)
    orth=add(origin,parallel,-1)
    out={k:[] for k in ['param','parallel','orth','norm','nll','gap','accuracy','common','common_all']}
    eval_ii=np.stack([idx['test_'+r] for r in REL])
    # Same controls for all four groups. Each + branch evaluates its own relation only.
    pub=idx[source+'_test']
    runs=np.random.default_rng(s)
    seq=runs.choice(idx[source],(steps,8),replace=True)
    losses=[]
    m={b:torch.zeros_like(x) for b,x in par.items()};v={b:torch.zeros_like(x) for b,x in par.items()}
    for t in range(steps+1):
        if t in POINTS:
            d=dif(par)
            for name,h in [('param',origin),('parallel',parallel),('orth',orth)]:
                out[name].append((dot(d,h)/dot(h,h)).cpu().numpy())
            out['norm'].append((dot(d,d)/dot(origin,origin)).sqrt().cpu().numpy())
            # All predictions inside each arm share the same measured parameters.
            ref=e.eval(eval_ii.reshape(-1),{b:z[:1] for b,z in par.items()},32)
            ep=e.eval(eval_ii,{b:z[1:] for b,z in par.items()},8 if e.name=='qwen8' else 12)
            for label,rv,pv in zip(('nll','gap','accuracy'),ref,ep):
                out[label].append(np.stack([rv.reshape(4,40),pv]))
            common=e.eval(pub,par,6 if e.name=='qwen8' else 16)[0]
            out['common_all'].append(common)
            out['common'].append(common.mean(1))
        if t==steps:break
        loss,g=e.lossgrad(seq[t],par);losses.append(loss.mean(1))
        if adam:
            for z,y in g.items():
                m[z]=m[z]*.9+y*.1
                v[z]=v[z]*.95+.05*y.square()
                par[z]=par[z]-eta*(m[z]/(1-.9**(t+1)))/((v[z]/(1-.95**(t+1))).sqrt()+1e-8)
        else:par=add(par,g,-eta)
    loss=torch.stack(losses).cpu().numpy()
    result={k:np.asarray(x) for k,x in out.items()}
    assert all(np.isfinite(a).all() for a in result.values())
    assert np.allclose(result['param'][0],1,atol=1e-5)
    np.savez_compressed(dest/'measure.npz',**result,seq=seq,train_loss=loss,points=accepted_points(steps),eval_ii=eval_ii)
    for j,label in enumerate(['skip']+REL):write_events(dest,loss[:,j],eta,8,label=label)
    event_check(dest,'skip',steps,8)
    save_state(dest/'final.pt',par,steps,eta,seq,optimizer=dict(m={k:x.cpu() for k,x in m.items()},v={k:x.cpu() for k,x in v.items()},b1=.9,b2=.95,eps=1e-8) if adam else None,
        intervention_count=[0,40,40,40,40],initial_delta={k:x.cpu() for k,x in written.items()})
    return dict(block=block,source=source,seed=s,lr=eta,optimizer='Adam' if adam else 'SGD',steps=steps,targets=steps*8,peak=torch.cuda.max_memory_allocated(),
         mean_path0=result['nll'][0,0].mean().item(),mean_plus0=result['nll'][0,1].mean().item(),mean_plusend=result['nll'][-1,1].mean().item(),
         mean_keep=result['param'][-1].mean().item(),mean_skipend=result['nll'][-1,0].mean().item(),initial_share=(dot(parallel,parallel)/dot(origin,origin)).tolist(),
         final_hash=sha(dest/'final.pt'),raw_hash=sha(dest/'measure.npz'),finite=True)
def run(name,folder,smokeonly=False):
    seed()
    rows,idx,tab=flowset(name)
    model=FrozenLM(CONFIG,CONFIG['checkpoints'][name])
    for k in CONFIG['checkpoints'][name]['layers']:
        start=time.time()
        d=WORK/folder/name/f'L{k}';d.mkdir(parents=True)
        e=Native(name,k,rows,model)
        setup_smoke(e,d/'smoke')
        if smokeonly:continue
        controls={str(i):rows[i]['group'] for i in range(len(rows))}
        dump(d/'input.json',dict(source={str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name('paired.py'),Path(__file__).with_name('natural_stream.py')]},
            model=CONFIG['checkpoints'][name],layer=k,device=torch.cuda.get_device_name(),seed=1214,ordering=REL,
            split={key:z.tolist() for key,z in idx.items()},group=controls,pid=os.getpid(),step_count=64,batch=8))
        gt=[e.grad(idx['train_'+rel]) for rel in REL]
        grad={b:torch.stack([x[b] for x in gt]) for b in 'QKV'};del gt
        note(name,k,'target directions',dot(grad,grad).sqrt().tolist())
        for source in ['copy','qa','text']:
            grams=grams_for(e,idx[source][:128])
            bases={b:basis(grams,b) for b in BLOCKS};del grams;torch.cuda.empty_cache()
            for block in BLOCKS:
                label=d/f'{source}_{block}';label.mkdir()
                U=bases[block]
                origin=dif(initwrite(grad,block,e.norm*.0001))
                if name!='qwen8':
                    fcsv(label/'calibration.csv',calibration(e,idx,source,block,U,origin))
                setting=[(.0002,s,False) for s in (SEEDS if name=='qwen06' else SEEDS[:1])]
                if name=='qwen06':setting.append((.0008,SEEDS[0],False))
                if name=='qwen06' and block in ['QK','V','QKV'] and source in ['copy','qa']:
                    setting.append((1.e-6,SEEDS[0],True))
                for eta,s,adam in setting:
                    path=label/f'{s}_{"adam" if adam else "sgd"}_{eta}';path.mkdir()
                    res=run_path(e,idx,grad,block,source,eta,s,64,U,path,adam=adam)
                    res['wall_s']=time.time()-start
                    dump(path/'receipt.json',res)
                    note(name,k,source,block,s,eta,round(res['mean_keep'],4),round(res['wall_s'],1))
            del bases
        dump(d/'complete.json',dict(model=name,layer=k,conditions=len(list(d.glob('*/*/receipt.json'))),wall_s=time.time()-start,eval_seq=e.nseq))
        del e;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
