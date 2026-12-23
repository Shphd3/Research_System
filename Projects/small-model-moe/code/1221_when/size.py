"""Post-hoc overlap check for attention mass changed at the target vs neighbors."""
from textdata import *
import csv
from collections import defaultdict
rep=counts(2,1)>0
w=csv.writer(open(L/'magnitude.csv','w'))
w.writerow('model repeated eligible target_n neighbor_n overlap diff lo hi'.split())
noise=np.random.default_rng(12211).standard_normal((5000,len(rows)))
for m in models:
    pa=[dict(np.load(O/f'patch_{m}_{d}.npz')) for d in domains]
    p={k:cat([a[k] for a in pa]) for k in pa[0]}
    for r in [0,1]:
        groups=defaultdict(lambda:[[],[]])
        pos=np.argwhere(p['valid']&(rep==r))
        for j,t in pos:
            for key in ['same','left','right']:
                # Same prediction and document can enter multiple bins. Group uncertainty by document.
                size=p[key+'_size'][j,t]
                groups[docdom[j],int(np.floor(2*np.log2(max(size,1e-9))))][int(key=='same')].append((j,p[key][j,t]-p['native'][j,t]))
        keep=[(a,b,min(len(a),len(b))) for a,b in groups.values() if min(len(a),len(b))>=5]
        scale=sum(t for a,b,t in keep)
        delta=0.; err=np.zeros(len(rows)); nn=[0,0]
        for a,b,t in keep:
            for i,v in enumerate((a,b)):
                ids,vs=map(np.array,zip(*v))
                wt=(2*i-1)*t/scale
                mu=vs.mean();delta+=mu*wt;nn[i]+=len(ids)
                np.add.at(err,ids,wt*(vs-mu)/len(vs))
        w.writerow([m,r,len(pos),*nn[::-1],scale,delta,*np.quantile(delta+noise@err,[.025,.975])])
