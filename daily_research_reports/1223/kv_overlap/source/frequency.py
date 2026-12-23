from geometry import *
bucket=np.load(O.parent/'1220_pair/d384/input/tok_bucket.npy')
out=[]
for panel in ['main','hold']:
    a=dict(np.load(O/f'{panel}_tv.npz'))
    b=bucket[np.load(O/f'{panel}_q.npz')['y']]
    n=len(b)
    boot=np.random.default_rng(122307).multinomial(n,np.ones(n)/n,size=5000)
    for t in range(1,10):
        x,y=[a[f'{t}_{tag}_delta'].astype(float) for tag in ('hi','lo')]
        sets=[]
        for name,m in [('low',b>=3),('head',b==0)]:
            sets.append((x[m].mean(),y[m].mean(),(boot@((x-y)*m).sum(1))/(boot@m.sum(1)),m.sum()))
        sets.append(tuple(i-j for i,j in zip(sets[0][:3],sets[1][:3]))+(sets[0][3]+sets[1][3],))
        for name,(i,j,bs,c) in zip(['low','head','low_minus_head'],sets):
            l,h=np.quantile(bs,[.025,.975]);out.append(dict(panel=panel,layer=t,group=name,targets=c,first=i,second=j,difference=i-j,lo=l,hi=h))
save('tv_frequency',out)
