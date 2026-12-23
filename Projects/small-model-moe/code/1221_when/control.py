from textdata import *
import csv,json
pan=list(map(json.loads,open(R/'1221_link/relations.jsonl')))
w=csv.writer(open(L/'relations.csv','w'))
w.writerow('model style task arm measure groups decisions successes mean lo hi'.split())
boot=np.random.default_rng(122121).multinomial(128,np.ones(128)/128,10000)/128
for m in models:
    for st in [0,1]:
        for j,k in enumerate(['single','direct','compose']):
            which='single' if not j else 'ids'
            ar=np.load(O/f'{m}_{st}_{which}.npy')
            if j:ar=ar.reshape(128,2,16,2,2)[:,j-1].reshape(-1,2,2)
            assert ar.shape==(2048,2,2)
            for col,label in enumerate('AB'):
                good=ar[:,col,0]>ar[:,col,1]
                out={'acc':good,'double_b':(good&good[np.arange(2048)^2]).reshape(-1,4)[:,:2]}
                if j==2:out['double_a']=(good&good[np.arange(2048)^4]).reshape(-1,8)[:,:4]
                for measure,arr in out.items():
                    mu=arr.reshape(128,-1).mean(1)
                    w.writerow([m,st,k,label,measure,128,arr.size,arr.sum(),mu.mean(),*np.quantile(boot@mu,[.025,.975])])
w=csv.writer(open(L/'groups.csv','w'))
w.writerow('model group targets gain_mean positive_fraction loss_above_0.5 loss_below_-0.5'.split())
for m in models:
    z=np.load(O/f'policy_{m}.npz')
    a=old(m)
    g=a['B']-a['A']
    for name,mask in [('read',z['chosen']==1),('reuse',z['chosen']==0)]:
        pp=g[mask&z['test'][:,None]]
        w.writerow([m,name,len(pp),pp.mean(),(pp>0).mean(),(pp>.5).sum(),(pp<-.5).sum()])
