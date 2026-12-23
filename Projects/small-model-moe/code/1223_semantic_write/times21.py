from statcommon import *
from probes21 import Xbow,readout
def random_words():
    x=Xbow(readset('questions'))
    x=x[:,np.flatnonzero(x.getnnz(axis=0)>0)]
    cache=J/'rndwords.npy'
    if not cache.exists():
        rr=[]
        for seed in range(122300,122320):
            W=np.random.default_rng(seed).standard_normal((x.shape[1],512))
            rr.append(readout(x@W))
        np.save(cache,np.stack(rr))
    z=np.load(cache);assert z.shape==(20,8,32,2,3)
    vals=hit(z).mean(3)
    out=[]
    for g in range(3):
        h=vals[...,g];per=h.reshape(20,-1).mean(1)
        out.append(dict(level=g+1,min_seed=per.min(),max_seed=per.max(),n_seeds=20,**stats(h.mean(0))))
    writecsv('lexical.csv',out)
    print('random',[(v['level'],round(v['mean'],4),round(v['min_seed'],4),round(v['max_seed'],4)) for v in out])
def order():
    rows=[]
    for a,s in allpoints():
        f=p0path(a,s)
        if not f.exists():continue
        raw=np.load(f)['lp']
        q=(raw[:,0]-raw[:,1]).reshape(8,32,2,3,2)
        for g in range(3):
            y=q[:,:,:,g,:];z=hit(y);by=hit(y.mean(-1))
            measures={'two_orders':(y.min(-1)>0).astype(float),'raw_average':z.mean(-1),'symmetrized':by,
                'earlier':z[...,0],'later':z[...,1], 'opposite':(y.min(-1)<0)&(y.max(-1)>0)}
            for name,x in measures.items():
                avg=x.mean(-1)
                rows.append(dict(model=a,step=s,level=g+1,cond=name,count=avg.sum()*2,trials=512,**stats(avg,8,len(STE[a])),
                 **groupci(avg),minstyle=min(stats(x[...,j])['l95'] for j in (0,1))))
    writecsv('order.csv',rows)
def timing():
    prim=csvread('p0_semantics.csv'); valid=csvread('p0_real.csv')
    records=[]
    for a in STE:
        for g in range(3):
            for mode in ['plain','nocue','code','shuffle']:
                for criterion,field in [('main','l95'),('over_time','lo_sim'),('block','subl'),('paired','pair_l95')]:
                    status=[];step=[]
                    for s in STE[a]:
                        rows=[r for r in prim if r['model']==a and r['step']==str(s) and r['mode']==mode and r['level']==str(g+1) and r['style']!='avg']
                        if len(rows)==0:continue
                        assert len(rows)==2
                        status.append(min(float(r[field]) for r in rows)>.5)
                        step.append(s)
                    if not step:continue
                    first=next((s for s,u in zip(step,status) if u),'')
                    onward=next((step[k] for k in range(len(step)) if all(status[k:])), '')
                    records.append(dict(model=a,mode=mode,level=g+1,rule=criterion,first=first,onward=onward,through=step[-1],
                      points=len(step),passed=sum(status),pattern=''.join('1' if t else '0' for t in status)))
    writecsv('timing.csv',records)
    print('step',[(r['mode'],r['level'],r['rule'],r['first'],r['onward']) for r in records if r['model']=='base' and r['mode'] in ['plain','nocue']])
if __name__=='__main__':random_words();order();timing()
