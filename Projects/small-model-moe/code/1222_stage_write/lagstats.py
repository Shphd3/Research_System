from measure import *
rows=[]
for panel in ['main','hold']:
    z=dict(np.load(O/(panel+'_lag.npz')))
    assert z['ref'].shape==np.load(O/(panel+'_raw.npz'))['ref'].shape
    n,q=z['ref'].shape;b=boots(n)
    for label in ['Done','Dall','rawone','rawall']:
        u={str(i):z[label+str(i)].astype(float).mean(1)-z['ref'].mean(1,dtype=float) for i in [2,4,7]}
        for i,j in [('2','4'),('4','7'),('2','7')]:u[i+'-'+j]=u[i]-u[j]
        for contrast,v in u.items():
            e,l,h=ci(v,b)
            rows.append(dict(panel=panel,docs=n,targets=n*q,prep=label[:-3],scope=label[-3:],layer=contrast,delta=e,lo=l,hi=h))
            if label=='Done' or '-' not in contrast:print(panel,label,contrast,*np.round([e,l,h],5))
write('lag',rows)
