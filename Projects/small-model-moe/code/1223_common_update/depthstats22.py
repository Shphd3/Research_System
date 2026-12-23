from stat22 import *
def read(name):return list(csv.DictReader(open(E/(name+'.csv'))))
def write_summary():
    vals=[];split=[];pt=[];nom=[];coeff=[]
    for s in [6000,3000,61036,100,250,500,1000]:
        p=W/f'depth{s}.npz'
        if not p.exists():continue
        z=np.load(p);L={k:v.astype(float).mean(1) for k,v in z.items()}
        assert all(np.isfinite(v).all() for v in L.values())
        if s==61036:assert np.max(abs(z['E']-np.load(W/'web.npz')['D']))<1e-4
        for k in L:
            if k.startswith('no0_'):nom.append(dict(step=s,t=k.split('_')[1],**stats(L[k]-L['E'])))
        if s==61036:continue
        main=s in (6000,3000)
        if main:zs=np.load(W/f'coeff{s}.npz')
        for a in (1,4,7):
            def add(k,x):vals.append(dict(step=s,stage=a,action=k,**stats(x)))
            r={k[1:]:v-L['E'] for k,v in L.items() if k[0]==str(a)}
            add('E_native',L['E'])
            for k,v in r.items():add(k,v)
            for i,j in [('A','D'),('Fa','Fb'),('KFa','KFb'),('KFa','A'),('KFa','Fa')]:
                add(i+'-'+j,r[i]-r[j])
            if not main:continue
            for k,j in [('A','B'),('A','C'),('B','C'),('R','B'),('RM','BM'),('insert','Fb'),('swap','Fb'),('rw','Fb'),('Fa','rw'),('Fa','insert'),('bIns','KFb'),('bSwap','KFb'),('bRw','KFb'),('bOld','KFb'),('bIns','bSwap'),('insert','swap')]:
                add(k+'-'+j,r[k]-r[j])
            for k in ['B','C','R']:
                den=r['A']-r['D'];num=r['A']-r[k]
                add(k+'_test90',.9*den-num)
                if stats(den)['lo']>0:
                    w=draws(len(num));ok=w@den>0
                    ratios=(w@num)[ok]/(w@den)[ok]
                    vals.append(dict(step=s,stage=a,action=k+'_fraction',n=len(num),mean=num.mean()/den.mean(),lo=np.quantile(ratios,.025),hi=np.quantile(ratios,.975)))
            x,y,p,d=[zs[str(a)+k].astype(float) for k in ('X','Y','P','W')]
            for h in range(4):
                def corr(b):
                    def unit(v):
                        u=v.reshape(-1,8);u=u-u.mean(0);return u/np.sqrt((u*u).sum(0))
                    return (unit(x[:,h])*unit(b)).sum(0)
                c=corr(y[:,h]);b=corr(np.roll(y[:,h],37,axis=1));q=corr(np.roll(y[:,h],1,axis=0))
                for j in range(8):coeff.append(dict(step=s,stage=a,head=h,axis=j,same=c[j],rotate=b[j],across=q[j]))
            energy=p.sum((1,2));energy0=d.sum((1,2));w=draws(len(p))
            lo,hi=np.quantile((w@energy)/(w@energy0),[.025,.975])
            def zmean(k):return np.mean([row[k] for row in coeff if row['step']==s and row['stage']==a])
            for k in [1,2,4,8,16,32]:
                t=[o for o in read('spectra'+str(s)) if int(o['stage'])==a and int(o['k'])==k]
                def mean(name):return np.mean([float(o[name]) for o in t])
                split.append(dict(step=s,stage=a,rank=k,top1=mean('first'),top2=mean('second'),overlap=mean('overlap'),same=zmean('same') if k==8 else '',rotate=zmean('rotate') if k==8 else '',cross=zmean('across') if k==8 else '',delta=energy.sum()/energy0.sum() if k==8 else '',delta_lo=lo if k==8 else '',delta_hi=hi if k==8 else ''))
    output('depth_effects',vals);output('depth_no0_web',nom);output('depth_geometry',split);output('depth_coeff',coeff)
    for step in [6000,3000,61036]:
        if not (W/f'identity{step}.npz').exists():continue
        z=np.load(W/f'identity{step}.npz')
        for task in ['token','prev']:
            for k in ['K','V','F','X']:
                for i,j in [(1,4),(1,7),(1,7 if step==61036 else 9),(4,7)]:
                    if i==1 and j==7 and step==61036 and any(r['step']==step and r['task']==task and r['change']==k+'7-'+k+'1' for r in pt):continue
                    pt.append(dict(step=step,task=task,change=k+str(j)+'-'+k+str(i),**stats(z[task+k+str(j)]-z[task+k+str(i)])))
            for t in ([1,2,4,7] if step==61036 else list(range(1,10))):
                for k in ['N','V']:pt.append(dict(step=step,task=task,change='F'+str(t)+'-'+k+str(t),**stats(z[task+'F'+str(t)]-z[task+k+str(t)])))
    output('depth_lexdiff',pt)
def final():
    mm=read('depth_mmlu');out=[]
    for k in sorted(set((a['step'],a['kind'],a['t'],a['form']) for a in mm)):
        a=[r for r in mm if (r['step'],r['kind'],r['t'],r['form'])==k];assert len(a)==5
        m=dict(step=k[0],kind=k[1],t=k[2],form=k[3])
        for name in ['same','other','inband']:
            v=[float(i[name]) for i in a]
            m.update({name:np.mean(v),name+'_min':min(v),name+'_max':max(v)})
        out.append(m)
    output('depth_bags',out)
if __name__=='__main__':
    write_summary()
    if (E/'depth_mmlu.csv').is_file():final()
