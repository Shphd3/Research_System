from replay import *
def run(out):
    seed()
    d=WORK/out;d.mkdir()
    rows,idx,_=flowset('qwen06',extra=False)
    e=Native('qwen06',19,rows)
    ch=e.smoke([2,17,90,154,308,490]);dump(d/'check.json',ch);assert ch['passed']
    grads={r:e.grad(idx['train_'+r]) for r in REL};stats=[];stats2=[];start=time.time()
    ref_public={s:e.eval(idx[s+'_test'],e.empty())[0][0] for s in ['copy','qa']}
    rnd=torch.Generator(device='cuda').manual_seed(40721)
    for a,source in enumerate(['other','qa','copy']):
        if source!='other':
            grams=grams_for(e,idx[source]);bases={b:basis(grams,b) for b in BLOCKS};del grams
        for j,tar in enumerate(REL):
            bg=np.concatenate([idx['train_'+r] for r in REL if r!=tar]) if source=='other' else idx[source]
            ii=idx['test_'+tar]
            base=e.eval(ii,e.empty())[0][0].astype(float)
            batches=np.random.default_rng(61214+a+11*j).permutation(bg).reshape(-1,8)
            grad=[e.grad(v) for v in batches]
            part={b:torch.stack([g[b] for g in grad]) for b in 'QKV'}
            noise={b:v-v.mean(0) for b,v in part.items()}
            # A second empirical mean on disjoint rows. Do not call it the population mean.
            controls={b:.5*(grads[tar][b]+torch.cat((noise[b],part[b][:len(batches)//2].mean(0,keepdim=True),part[b][len(batches)//2:].mean(0,keepdim=True)))) for b in 'QKV'}
            for b in BLOCKS:
                for eta in [.00005,.0001,.0002,.0004,.0008]:
                    moves={p:-eta*controls[p] for p in b}
                    losses=e.eval(ii,moves,4)[0].astype(float)
                    stats2.append(dict(target=tar,source=source,block=b,eta=eta,noiseonly=losses[:-2].mean(),half_a=losses[-2].mean(),half_b=losses[-1].mean()))
                if source=='other':continue
                g={p:grads[tar][p][None] for p in b}
                pr=projection(g,bases[b]);perp=add(g,pr,-1)
                size=e.norm*.0001
                ref=dot(g,g).sqrt()
                scale=dot(perp,perp).sqrt()/ref
                raw=concat(g).flatten()
                dirs=[g,perp,{p:v*scale for p,v in g.items()}]
                for rep in range(3):
                    # Gaussian rank-8 draw via the exact distribution of a vector's projection.
                    # Work directly with QR to keep the realized operation inspectable.
                    x=torch.randn(raw.numel(),8,device='cuda',generator=rnd)
                    U=torch.linalg.qr(x,mode='reduced').Q
                    y=raw-U@(U.T@raw)
                    dirs.append({p:w.view(1,-1) for p,w in zip(b,y.split([e.dims[p] for p in b]))})
                bag={p:torch.cat([r[p] for r in dirs],0) for p in b}
                for dose in [.5,1.,2.,4.]:
                    mv={p:-v*(dose*size/ref) for p,v in bag.items()}
                    le=e.eval(ii,mv,8)[0].astype(float)-base
                    lc=e.eval(idx[source+'_test'],mv,8)[0].astype(float)-ref_public[source]
                    for c,label in enumerate(['raw','remove','matched','random1','random2','random3']):
                        stats.append(dict(target=tar,source=source,block=b,dose=dose,setting=label,norm=float(dot(mv,mv)[c].sqrt()),eta=float(dose*size/ref),kappa=float(1-scale[0]**2),dnll=le[c].mean(),dc=lc[c].mean(),harm=(lc[c]>.1).mean(),within=lc[c].mean()<=.01 and (lc[c]>.1).mean()<=.05))
            note(source,tar,'extra',round(time.time()-start,1))
    fcsv(d/'projection.csv',stats);fcsv(d/'noiseonly.csv',stats2)
    dump(d/'complete.json',dict(seconds=time.time()-start,source=sha(Path(__file__)),proj=len(stats),noise=len(stats2)))
if __name__=='__main__':run(sys.argv[1])
