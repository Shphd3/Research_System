from stats import *
o,l=map(Path,sys.argv[1:3])
panel=json.loads((o/'questions.json').read_text())
i=np.arange(len(panel));N=len(i)
def data(k):return np.asarray([p[k] for p in panel])
y,g,order,phr,q,cats,style=map(data,['correct','group','order','phrase','q','cats','style'])
assert np.array_equal(data('g'),i//64)
assert (y==data('both')[i,q]).all()
def group(x):return x.reshape(32,-1).mean(1)
w=weights(32);w16=weights(16)
res=[];sub=[];att=[]
ok=True
for case in SCENARIOS:
    f=o/f'ask_{case}.npz'
    if not f.exists():ok=False;continue
    blob={k:z.astype(float) for k,z in np.load(f).items()}
    ma={}
    for layer in [7,8,9]:
        a=blob['att'+str(layer)]
        target=a[i,:,q];unasked=a[i^1,:,q]
        ma['m'+str(layer)]=target-unasked
        ma['T'+str(layer)]=target
        ma['U'+str(layer)]=unasked
    ma['m8-m7']=ma['m8']-ma['m7']
    ma['m9-m8']=ma['m9']-ma['m8']
    for head in list(range(8))+['mean']:
        att+=ci({m:group(a.mean(1) if head=='mean' else a[:,head]) for m,a in ma.items()},w,case=case,head=head,n=N,groups=32)
    for lex in [0,1]:
        metrics={}
        for path,mat in blob.items():
            if path.startswith('att'):continue
            a=mat[:,lex]
            t=a[i,y]-a[i,y^1]
            u=a[i^1,y]-a[i^1,y^1]
            opts=np.column_stack([y,y^1,y[i^1],y[i^1]^1])
            c=a[i[:,None],opts]
            win=c[:,0]>c[:,1:].max(1)
            pair=win&win[i^1]
            # Did the correct category win independent of the item?
            cat=c[:,:2].max(1)>c[:,2:].max(1)
            metrics[path]=dict(T=t,U=u,I=t-u,alias_ce=-np.logaddexp(mat[i,0,y],mat[i,1,y]),four=win*1.,binary=(t>0)*1.,dual=pair*1.,cat=cat*1.,
                               category_both=(cat&cat[i^1])*1.)
        comp=dict(AB='AB',AD='AD',AE='AE',DF='DF',BF='BF',FE='FE',inter='ABFD',DE='DE')
        comp.update({'A_'+p:('A',p) for p in ['source','V0','q7','q8','q9','qdelta','fixed_E','fixed_B','fixed_D']})
        comp.update({'resp_'+p:('fixed_'+p,p) for p in 'BDE'})
        for name,ls in comp.items():
            metrics[name]={m:sum((1 if j%2==0 else -1)*metrics[p][m] for j,p in enumerate(ls)) for m in metrics['A']}
        for path,ms in metrics.items():
            res+=ci({m:group(v) for m,v in ms.items()},w,case=case,lex=lex,path=path,n=N,groups=32)
            if path not in ['A','D','B','F','E','AB','AD','AE','A_q7','A_q8','A_q9','A_qdelta','resp_B','resp_D','resp_E']:continue
            for label,part in [('first',q==order),('last',q!=order),('matched',phr==0),('other',phr==1),('style0',style==0),('style1',style==1),('pair0',g==0),('pair1',g==1)]:
                ng=len(np.unique((i//64)[part]))
                # Keep full paired blocks in the resample.
                ss=ms['I'][part].reshape(ng,-1).mean(1)
                wt=w if ng==32 else w16
                v=wt@ss
                sub.append(dict(case=case,lex=lex,path=path,stratum=label,n=int(part.sum()),groups=ng,**{m:s[part].mean() for m,s in ms.items()},
                           I_lo=np.quantile(v,.025),I_hi=np.quantile(v,.975)))
        print(case,lex,'A',*[m+'=%.3f'%metrics['A'][m].mean() for m in ['T','U','I','four','dual']],*[p+'=%.3f'%metrics[p]['I'].mean() for p in ['AB','AD','AE','A_q7','A_q8','A_q9','A_qdelta']],flush=True)
for name,r in [('ask',res),('ask_strata',sub),('ask_mass',att)]:write((l if ok else o)/(name+'.csv'),r)
