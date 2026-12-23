from measure import *
rows=[]
for panel in ('main','hold'):
    m=dict(np.load(O/(panel+'_age.npz')))
    lag=dict(np.load(O/(panel+'_lag.npz')))
    ref=lag['ref'].astype(float).mean(1)
    n=len(ref);b=boots(n)
    for mode in ('raw','trim'):
        for age in (1,2,3):
            z={str(t):m[f'{mode}_{t}_{age}'].mean(1,dtype=float)-ref for t in ([2,4,7] if age==1 else [4,7])}
            z['4-7']=z['4']-z['7']
            if age==1:
                z['2-4']=z['2']-z['4']
                if mode=='trim':
                    for t in (2,4,7):
                        z['D-trim'+str(t)]=lag['Done'+str(t)].mean(1,dtype=float)-ref-z[str(t)]
            for name,v in z.items():
                e,l,h=ci(v,b)
                rows.append(dict(panel=panel,docs=n,targets=n*32,prep=mode,lag=age,layer=name,delta=e,lo=l,hi=h))
                print(panel,mode,age,name,*np.round([e,l,h],5))
write('age',rows)
