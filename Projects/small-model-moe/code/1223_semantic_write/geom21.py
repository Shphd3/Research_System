from statcommon import *
import os,sys,importlib.util,time
os.environ['KOUT']=str(J.parent/'1223_k_overlap')
def prior():
    spec=importlib.util.spec_from_file_location('old_geom',C.parent/'1223_k_overlap/geometry.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
def tr(x):return np.swapaxes(x,-1,-2)
def top(g):return np.linalg.eigh(g)[1][...,-8:]
def ov(x,y):return np.square(tr(x)@y).sum((-2,-1))/x.shape[-1]
def calc(z):
    # [bags,4,rows,128]
    mu=z.mean(-2,keepdims=True)
    g=tr(z)@z
    gc=g-z.shape[-2]*tr(mu)@mu
    w,v=np.linalg.eigh(gc)
    w=np.maximum(w,0)[...,::-1]
    mean=z.shape[-2]*np.square(mu).sum((-2,-1))/np.trace(g,axis1=-2,axis2=-1)
    ratio=w[...,:8].sum(-1)/w.sum(-1)
    return dict(raw=top(g),center=v[...,-8:],mean=mean,eight=ratio)
def assignment(groups,rng):
    # 16 x 8 distinct question indices per block; group labels are the inherited 4x4 convention.
    assert groups.shape==(16,8)
    within=groups.reshape(4,4,4,2).transpose(0,2,1,3).reshape(16,8)
    bands=np.stack([rng.permutation(x.ravel()) for x in groups.reshape(4,32)])
    mixed=bands.reshape(4,16,2).transpose(1,0,2).reshape(16,8)
    for label,ix in [('subject',groups),('broad',within),('mixed',mixed)]:
        assert np.array_equal(np.sort(ix.ravel()),np.sort(groups.ravel()))
        yield label,ix
def get(file):
    return np.load(J/f'bag_base_061036_{file}.npz')
def views(z,idx,kind='K',which=[1,2]):
    return {i:calc(z[kind+str(i)][idx].transpose(0,2,1,3,4).reshape(len(idx),4,-1,128).astype('d')) for i in which}
def withindif(ps,layer=2):
    # disjoint bags per category; same exact indices for every depth
    arr=ps.reshape(16,-1,4,128,8);b=arr.shape[1]
    ref=np.roll(arr,b//2,axis=1)
    v=ov(arr[:,None],ref[None,:]).mean((2,3))
    ids=np.arange(16)
    return dict(same=float(np.diag(v).mean()),other=float(v[(ids//4)[:,None]!=(ids//4)].mean()),inband=float(v[((ids//4)[:,None]==(ids//4))&~np.eye(16,dtype=bool)].mean()))
def oldnew():
    old=prior()
    rows=[];conds=[];sisters=[];data=[]
    prev=csvread('geometry.csv',R.parent.parent/'kv_overlap/data')
    for p,n in [('m32',32),('m24',16)]:
        for aa in ['native','scramble']:
            z=dict(get(p+'_'+aa))
            print(p,aa,'start',flush=True)
            for rep in range(5):
                for name,ix in old.assignments(n,20,1223090+rep):
                    if name=='shuffled':continue
                    ids=ix[:,::20]//20
                    for kind in (['K','F','V'] if not rep else ['K']):
                        views0=views(z,ids,kind)
                        tag=dict(panel=p,order=aa,group=name,kind=kind,draw=rep,bags=len(ix))
                        for key0 in ['raw','center']:
                            a,b=views0[1][key0],views0[2][key0]
                            vals=ov(a,b)
                            rows.append(dict(**tag,form=key0,overlap=vals.mean(),**{'h'+str(i):k for i,k in enumerate(vals.mean(0))}))
                            if name=='subject':
                                sisters.append(dict(**tag,form=key0,**withindif(b)))
                        for i in [1,2]:
                            if not rep:conds.append(dict(**tag,layer=i,mean=views0[i]['mean'].mean(),eight=views0[i]['eight'].mean()))
                if not rep:
                    writecsv('bag_progress.csv',rows,J)
            # independent sets permitting reallocation of 128 questions at a time
            rng=np.random.default_rng(1223)
            ids=np.array([rng.permutation(n)+i*n for i in range(16)])
            sub=ids.reshape(16,-1,8)
            for block in range(n//8):
                for name,ix in assignment(sub[:,block,:],rng):
                    ref=views(z,ix,which=[1,2,4,7])
                    for i,j in [(1,2),(2,4),(4,7)]:
                        for m in ['raw','center']:
                            values=ov(ref[i][m],ref[j][m]).mean(1)
                            data.append(dict(panel=p,order=aa,block=block,group=name,form=m,i=i,j=j,n=128,mean=values.mean()))
            print(p,aa,'done',flush=True)
    writecsv('bag_draws.csv',rows);writecsv('bag_states.csv',conds)
    writecsv('bag_within.csv',sisters);writecsv('bag_blocks.csv',data)
    agg=[]
    for tag in {tuple(r[v] for v in ('panel','order','form','kind')) for r in rows}:
        p,o,m,k=tag
        select=lambda x:[r for r in x if tuple(r[v] for v in ('panel','order','form','kind'))==tag]
        cut=select(rows);within=select(sisters)
        vals={l:np.array([r['overlap'] for r in cut if r['group']==l]) for l in ('subject','broad','mixed')}
        d=vals['subject']-vals['mixed']
        rr={l:np.mean([a[l] for a in within]) for l in ['same','other','inband']}
        ph={'draws':len(d),'subject':vals['subject'].mean(),'broad':vals['broad'].mean(),'mixed':vals['mixed'].mean(),'change':d.mean(),'min_change':d.min(),'max_change':d.max(),'within_change':rr['same']-rr['other'],**rr}
        if k=='K' and o=='native':
            metric='overlap_'+('raw' if m=='raw' else 'centered')
            hist={r['grouping']:float(r['value']) for r in prev if r['panel']==p and r['T']=='20' and r['metric']==metric and r['kind']=='K' and r['early']=='1' and r['late']=='2'}
            ph['maxdiff_old']=max(abs(ph[x]-hist[x]) for x in vals)
        agg.append(dict(panel=p,order=o,form=m,kind=k,**ph))
    writecsv('bag_summary.csv',sorted(agg,key=lambda x:(x['panel'],x['order'],x['form'],x['kind'])))
    for r in agg:
        if r['kind']=='K':print(r['panel'],r['order'],r['form'],*(round(100*r[k],3) for k in ('subject','mixed','change','within_change')),r.get('maxdiff_old'))
def white():
    params=np.load(J/'maps_base_061036.npz')
    w=params['W1'];assert np.array_equal(w,params['W2'])
    u,s,v=np.linalg.svd(w,full_matrices=False)
    we=(u@v)*np.sqrt(np.square(s).mean(-1))[:,None,None]
    assert np.allclose(np.linalg.norm(w,axis=(1,2)),np.linalg.norm(we,axis=(1,2)))
    wnorm=params['norm1']
    rng=np.random.default_rng(1223)
    freq=1.e6**(-np.arange(0,128,2)/128)
    ang=np.arange(20)[:,None]*np.tile(freq,2)[None]
    c=np.tile(np.cos(ang),(8,1));sn=np.tile(np.sin(ang),(8,1))
    rows=[]
    for r in range(0,64,8):
        # independent samples across the two passes and across 64 bags
        z=rng.normal(size=(16,160,384))
        for label,W in [('trained',w),('flat',we)]:
            lin=z[:,None]@tr(W)
            rms=lin/np.sqrt(np.square(lin).mean(-1,keepdims=True)+1e-6)*wnorm
            rot=rms*c+np.concatenate([-rms[...,64:],rms[...,:64]],-1)*sn
            for phase,x in [('linear',lin),('rms',rms),('rope',rot)]:
                p=top(tr(x)@x)
                vals=ov(p[:8],p[8:])
                for j in range(8):
                    rows.append(dict(draw=r+j,weight=label,phase=phase,avg=vals[j].mean(),**{f'h{k}':v for k,v in enumerate(vals[j])}))
    writecsv('noise_draws.csv',rows)
    out=[]
    for p in ['linear','rms','rope']:
        w,f=[np.array([r['avg'] for r in rows if r['weight']==k and r['phase']==p]) for k in ['trained','flat']]
        out.append(dict(stage=p,native=w.mean(),flat=f.mean(),**stats(w-f,1)))
    print(out,flush=True);writecsv('noise.csv',out)
def common():
    out=[]
    for arm,s in [('base',61036),('full',3000),('full',6000)]:
        path=J/f'maps_{key(arm,s)}.npz'
        if not path.exists():continue
        mo=dict(np.load(path))
        for i,j in [(1,2)]+([(4,5)] if arm=='full' else []):
            for layer in [i,j]:
                for g in ('hi','lo','rnd','prj','w8_','p4_'):
                    sub=mo[g+str(layer)]
                    for source in ['controlled','m32','m24']:
                        if source=='controlled':
                            pcs=mo['pcs'+str(layer)];mu=mo['mu'+str(layer)]
                            pc0=mo['p4_'+str(layer)]
                        else:
                            if arm!='base':continue
                            z=get(source+'_native')['K'+str(layer)].transpose(1,0,2,3).reshape(4,-1,128).astype('d')
                            mu=z.mean(1)
                            pcs=top(tr(z-mu[:,None])@(z-mu[:,None]))
                            pc0=pcs[...,-4:]
                        mu=mu/np.linalg.norm(mu,axis=1,keepdims=True)
                        mualign=np.square(mu[:,None]@sub).sum((-2,-1))
                        e=np.square(tr(sub)@mo['W'+str(layer)]).sum((-2,-1))/np.square(mo['W'+str(layer)]).sum((-2,-1))
                        each=ov(sub,pcs);r=ov(sub,pc0)
                        cos=mo[f'cos{i}_{j}']
                        for h in range(4):
                            side=cos[h,:4] if g=='hi' else cos[h,4:] if g=='lo' else np.zeros(4)
                            out.append(dict(model=arm,step=s,t=layer,h=h,source=source,group=g,mean_align=mualign[h],fraction_W=e[h],
                                overlap8=each[h],overlap4=r[h],overlap_prj=ov(sub,mo['prj'+str(layer)])[h],cos2=np.mean(side**2) if g in ('hi','lo') else ''))
    writecsv('common_axes.csv',out)
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
