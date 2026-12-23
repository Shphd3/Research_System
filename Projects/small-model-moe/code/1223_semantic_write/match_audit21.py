"""Retrospective arithmetic audit of S8 and E21. No change to the primary outcomes or to the bins."""
from reports21 import *
def raw(s,part):
    z=np.load(J/f'slice_{s}_questions_plain_{part}.npz')
    for k in ('ref','m63','m0'):
        assert z[k].shape==(3072,2)
    assert (z['fam'].reshape(256,2,3,2)[:,0,0,0]//64==np.repeat(np.arange(8),32)).all()
    return tuple(margin(z,k).reshape(256,2,3) for k in ('ref','m63','m0'))
def calc(s):
    root,a,b=raw(s,'hold');_,p,q=raw(s,'fit')
    assert set(np.load(J/f'slice_{s}_questions_plain_hold.npz')['fam']).isdisjoint(np.load(J/f'slice_{s}_questions_plain_fit.npz')['fam'])
    w=np.vstack((np.full((1,256),1/256),bootw(8,32)))
    # Same role for every family in the holdout, a separate stratified sample for the fit arm.
    u=np.random.default_rng(62099).multinomial(32,[1/32]*32,(5000,8)).reshape(5000,256)/256
    u=np.vstack((np.full((1,256),1/256),u))
    conditional=[];support=[]
    for t in [0,2]:
        ix=np.searchsorted([-4,-2,-1,0,1,2,4],root[...,t],side='right')
        ix=(ix[...,None]==np.arange(8)).astype(float)
        assert (ix.sum(-1)==1).all()
        conditional.append(ix)
        support.append(w@ix.mean(1))
    common=np.minimum(*support)
    overlap=common.sum(1)
    assert overlap.min()>0
    common/=overlap[:,None]
    info=[];pieces={}
    for t,lab,ix,z in zip([0,2],['G1','G3'],conditional,support):
        d=a[...,t]-b[...,t]
        r=p[...,t]-q[...,t]
        def apply(variable):
            raw=w@variable.mean(1)
            avg=w@(variable[...,None]*ix).mean(1)
            refined=(common*np.divide(avg,z,out=np.zeros_like(avg),where=z>0)).sum(1)
            return np.stack([raw,refined])
        tot=apply(d)
        for j,mt in enumerate([False,True]):
            ref=getact(s,'benefit_KF',lab,mt=mt)
            np.testing.assert_allclose(arr(ref),[tot[j,0],*np.quantile(tot[j,1:],[.025,.975])],atol=1.e-10,rtol=0)
        components=[]
        for node in range(1<<t):
            cat=np.arange(256)//(256>>t)
            m=(cat==node).astype(float)
            sign=(1-2*((np.arange(256)//(128>>t))%2))*m
            # b is a signed correct-minus-competitor score, undo its orientation in fit.
            change=(u@(r.mean(1)*sign))*(1<<t)
            wsign=apply(np.broadcast_to(sign[:,None],d.shape))
            wm=apply(np.broadcast_to(m[:,None],d.shape))
            assert np.max(abs(wsign[0]))<1.e-12
            by=wsign*change
            components.append(by)
            info.append(dict(step=s,level=lab,node=node,support=overlap[0],left_mass=(wm[1,0]+wsign[1,0])/2,right_mass=(wm[1,0]-wsign[1,0])/2,
                fit_change=change[0],weighted_offset=by[1,0]))
            if sel('cal_params',mode='plain',step=s):
                par=lambda source:num(row('cal_params',mode='plain',step=s,level=t+1,source=source,node=node),'offset')
                np.testing.assert_allclose(par('new')-par('old'),change[0],atol=1.e-10)
        off=sum(components)
        assert abs(off[0]).max()<1.e-12
        pieces[lab]=dict(total=tot,offset=off,remainder=tot-off)
    pieces['G3-G1']={key:pieces['G3'][key]-pieces['G1'][key] for key in pieces['G1']}
    rows=[]
    for lab,kv in pieces.items():
        for item,values in kv.items():
            for name,seq in zip(['all','matched'],values):
                low,hi=np.quantile(seq[1:],[.025,.975])
                rows.append(dict(step=s,level=lab,panel=name,item=item,n_fit=256,n_hold=256,mean=seq[0],l95=low,h95=hi))
                if name=='matched':print(s,lab,item,*np.round([seq[0],low,hi],5))
    return rows,info
if __name__=='__main__':
    data=[];info=[]
    for s in [3000,6000]:
        if not (J/f'slice_{s}_questions_plain_fit.npz').is_file():continue
        a,b=calc(s);data+=a;info+=b
    writecsv('match_parts.csv',data);writecsv('match_mass.csv',info)
