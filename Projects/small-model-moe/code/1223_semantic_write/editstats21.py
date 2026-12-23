from statcommon import *
def read(path):
    p=np.load(path)
    r={k:margin(p,k) for k in p.files if p[k].ndim==2 and p[k].shape[-1]==2}
    assert 'ref' in r
    assert p['max_ref']<1.e-4 and max(p['err'])<1.e-4
    return r
def eff(v,cond,record):
    out=[]
    for g,k in enumerate(('G1','G2','G3')):
        a=v[...,g]
        out.append(dict(**record,measure=cond,level=k,**stats(a.mean(-1),len(a)),
                        styleA=a[:,:,0].mean(),styleB=a[:,:,1].mean(),
                        pos=(a>0).mean(),zero=(a==0).mean()))
    a=v[...,2]-v[...,0]
    out.append(dict(**record,measure=cond,level='G3-G1',**stats(a.mean(-1),len(a)),styleA=a[...,0].mean(),styleB=a[...,1].mean(),
                    pos=(a>0).mean(),zero=(a==0).mean()))
    return out
def match(ref,v):
    # G1 and G3 support matched by full margin bin. Unit remains the family (both styles).
    cuts=np.array([-4,-2,-1,0,1,2,4])
    weights=bootw(len(ref),32)
    q=np.vstack((np.ones((1,weights.shape[1]))/weights.shape[1],weights))
    bins=[];local=[]
    for g in (0,2):
        ix=np.searchsorted(cuts,ref[...,g],side='right')
        b=(ix[...,None]==np.arange(8)).reshape(-1,2,8)
        d=q@b.mean(1)
        y=q@(b*v[...,g].reshape(-1,2,1)).mean(1)
        bins.append(d)
        local.append(y/d.clip(1e-12))
    common=np.minimum(*bins)
    v=common.sum(1)
    mah=(common*local[0]).sum(1)/v.clip(1e-12)
    maf=(common*local[1]).sum(1)/v.clip(1e-12)
    out=[]
    for name,z in [('G1',mah),('G3',maf),('G3-G1',maf-mah)]:
        low,high,bl,bh=np.quantile(z[1:],[.025,.975,.025/3,1-.025/3])
        out.append(dict(level=name,n=q.shape[1],mean=z[0],l95=low,h95=high,lo_sim=bl,hi_sim=bh,coverage=v[0],min_coverage=np.quantile(v[1:],.025)))
    return out
def turn(mref,y,tag):
    out=[]
    for k,name in enumerate(['G1','G2','G3']):
        before=mref[...,k];after=y[...,k]
        a=hit(before);u=hit(after)
        diff=a-u
        out.append(dict(**tag,level=name,prompts=a.size,ref=a.mean(),post=u.mean(),lost=int(((a==1)&(u==0)).sum()),gained=int(((a==0)&(u==1)).sum()),
            **stats(diff.mean(-1),len(before)),**{'abs_'+k:v for k,v in stats(np.abs(before-after).mean(-1),len(before)).items() if k in ('mean','l95','h95')}))
    return out
def main():
    E=[];T=[];M=[];A=[];H=[];offset_by=[];bias=[]
    for p in sorted([*J.glob('h2_*npz'),*J.glob('h3_*npz')]):
        px=p.stem.split('_');ty,a,s,t,task=px[:5];mode='_'.join(px[5:])
        if task!='questions':continue
        tag=dict(test=ty,model=a,step=int(s),layer=int(t),mode=mode)
        aux=np.load(p.parent/('aux_'+p.name));r=read(p)
        orig=r['ref']
        print('process',p.name,'duplicate',float(aux['max_dup_tv']),flush=True)
        pref='t'+t+'_'
        vs={k.removeprefix(pref):v for k,v in r.items()}
        corr={}
        for j,v in vs.items():
            if j=='ref':continue
            corr['cost_'+j]=orig-v
            T.extend(turn(orig,v,{**tag,'action':j}))
            # Changing evidence, constant label movement and direction opposed to truth
            for g in (0,1,2):
                for node in range(1<<g):
                    ix=np.arange(8)//(8>>g)==node
                    z=orig[ix,...,g]-v[ix,...,g];l,q=np.split(z,2)
                    bias.append(dict(**tag,action=j,level=g+1,node=node,damage=z.mean(),drift=(l.mean()-q.mean())/2,
                                      left=l.mean(),right=q.mean(),**stats(z.mean(-1),len(z))))
        if ty=='h2':
            for name,one,two in [('H-L','hi','lo'),('H-R','hi','rnd'),('H-W','hi','prj'),('L-R','lo','rnd'),('L-W','lo','prj'),('raw_H-L','off_hi','off_lo')]:
                if one in vs and two in vs:corr[name]=vs[two]-vs[one]
        else:
            for n in ['KF','K','F','stem_KF','stem_K','stem_F','last_KF','last_K','last_F','rest_KF']:
                if n+'4' in vs:corr['benefit_'+n]=vs[n+'5']-vs[n+'4']
            corr['exact_K_F5']=vs['KF5']-vs['K4F5']
            corr['exact_F_K5']=vs['KF5']-vs['K5F4']
            corr['K_shapley']=.5*((vs['KF5']-vs['K4F5'])+(vs['K5F4']-vs['KF4']))
            corr['F_shapley']=.5*((vs['KF5']-vs['K5F4'])+(vs['K4F5']-vs['KF4']))
            assert np.allclose(corr['K_shapley']+corr['F_shapley'],corr['benefit_KF'])
            corr['kxf']=vs['KF5']-vs['K5F4']-vs['K4F5']+vs['KF4']
            for name in ['back_hi','back_lo','back_prj','back_rnd']:
                corr['rescue_'+name]=vs[name]-vs['K4F5']
            corr['rescue_H-L']=vs['back_hi']-vs['back_lo']
            corr['new_value']=vs['val5']-vs['K5F4']
            corr['reweight']=vs['rew5']-vs['K5F4']
            corr['value_shapley']=.5*(corr['new_value']+(vs['KF5']-vs['rew5']))
            corr['rew_shapley']=.5*(corr['reweight']+(vs['KF5']-vs['val5']))
            corr['interaction_span']=corr['benefit_KF']-corr.get('benefit_rest_KF',0)-corr.get('benefit_stem_KF',0)
        for field,v in corr.items():
            for kind,sel in [('all',slice(0,8)),('algebra',slice(0,2)),('calculus',slice(2,4)),('mechanics',slice(4,6)),('electricity',slice(6,8))]:
                if kind!='all' and field not in ('H-L','cost_hi','cost_lo','cost_prj','cost_rnd','benefit_KF','benefit_K','benefit_F','benefit_stem_KF','benefit_rest_KF','rescue_H-L','K_shapley','F_shapley'):continue
                E.extend(eff(v[sel],field,{**tag,'subset':kind}))
                if field in ('H-L','benefit_KF','benefit_K','benefit_F','benefit_stem_KF','benefit_rest_KF','cost_KF4','cost_KF5','K_shapley','F_shapley'):
                    for u in match(orig[sel],v[sel]):M.append(dict(**tag,subset=kind,measure=field,**u))
        for k in aux.files:
            if k.startswith('max_'):continue
            z=aux[k]; assert z.shape[1]==8
            avg=pack(z.mean(-1))
            for g in range(3):
                v=avg[...,g].mean(-1)
                A.append(dict(**tag,item=k.removeprefix(pref),level=g+1,**stats(v),p05=np.quantile(v,.05),p95=np.quantile(v,.95)))
            if k.endswith('_tv') or 'q2_' in k:
                for head in range(8):
                    H.append(dict(**tag,item=k.removeprefix(pref),head=head,mean=z[:,head].mean(),p95=np.quantile(z[:,head],.95)))
    for name,z in [('effects',E),('flips',T),('matched',M),('movement',A),('perqueryhead',H),('drift',bias)]:
        if z:writecsv(name+'.csv',z)
    for row in E:
        if row['measure'] in ('H-L','benefit_KF','K_shapley','F_shapley','benefit_stem_KF','benefit_rest_KF') and row['subset']=='all' and row['level']!='G2':
            print(row['model'],row['step'],row['layer'],row['mode'],row['measure'],row['level'],*(round(row[j],6) for j in ('mean','l95','h95')))
if __name__=='__main__':main()
