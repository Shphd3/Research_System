"""S6b. Exact same head-row dose controls for using old key coefficients."""
import shares21 as shares
from shares21 import *
def location(a,s,t,ds):return J/f'dose_{key(a,s)}_{t}_{ds}.npz'
def directions2(p,t,basis):
    w=2 if t in (2,3) else 5
    q=p.q[t];x,ff=p.mem[w]
    k,ok=rep(x),rep(p.mem[w-1][0])
    v=rep(torch.cat((p.v[0],ff),-1))
    mask=p.m[t][None,None]
    sc=q@k.transpose(-1,-2)/math.sqrt(128)
    a=soft(sc,mask)
    z=a.sum(-1)*0
    yield 'new',p.suffix({t:(x,ff)}),z,z
    yield 'old',p.suffix({t:(p.mem[w-1][0],ff)}),z,z
    def apply(tag,alpha):
        d=(alpha-a)@v
        p.delta=d
        return tag,p.editall({t:(x,ff)}),totalvar(a,alpha),torch.linalg.vector_norm(d,dim=-1)
    for group in ['hi','lo']:
        u=basis[group+str(w)].repeat_interleave(2,0)
        qs=q@u/math.sqrt(128);cur=k@u;old=ok@u
        def sub(alt):return qs@(cur-alt).transpose(-1,-2)
        stay=sub(old)
        zero=sub(0)
        # Fixed answer-independent centering shifts every legal logit by one row constant.
        avg=sub(basis['mean'+group+str(w)].repeat_interleave(2,0)[:,None,:])
        assert (soft(sc-zero,mask)-soft(sc-avg,mask)).abs().max().item()<1.e-5
        # First token kept unchanged in both arms of the protect control.
        shift=torch.cat([old[:,:,:1],old[:,:,:-1]],dim=-2)
        first=shift.clone();first[:,:,:1]=cur[:,:,:1]
        safe=torch.cat([cur[:,:,:1],old[:,:,1:]],dim=-2)
        orth=torch.roll(old,shifts=1,dims=-1)
        tests=[('erase',zero,stay),('rotate',sub(orth),stay),('reverse',sub(-old),stay),
            ('shift',sub(shift),stay),('protected',sub(first),sub(safe))]
        for tag,bad,good in tests:
            prefix=group+'_'+tag
            ab=soft(sc-bad,mask);ag=soft(sc-good,mask)
            yield apply(prefix+'_bad',ab)
            if tag=='erase' or tag=='protected':yield apply(prefix+'_good',ag)
            goal=torch.minimum(totalvar(ab,a),totalvar(ag,a))
            for name,d in [('b',bad),('g',good)]:
                pred,al=fit_tv(sc,d,mask,a,goal)
                assert (totalvar(pred,a)-goal).abs().max().item()<3e-5
                yield apply(prefix+'_'+name,pred)
def tables2():
    out=[]
    for tag,z in shares.gen():
        web=tag['panel']=='web'
        q=np.load(J/('share_'+location(tag['model'],tag['step'],tag['reader'],tag['panel']).name[5:]))
        assert abs(z['new']-q['new']).max()<1.e-4
        for h in ['hi','lo']:
            for pre,old in [('erase_bad','erase'),('erase_good','keepold')]:
                err=abs(z[h+'_'+pre]-q[old+'_'+h]).max()
                # Different dot-product order in the four-dimensional calculation
                print('reordered',tag['step'],tag['reader'],tag['panel'],h,old,'mean',abs(z[h+'_'+pre]-q[old+'_'+h]).mean(),'max',err)
        for level in ([0] if web else [1,2,3]):
            val=lambda k:z[k].mean(-1) if web else margin(z,k)[...,level-1]
            num=lambda k:float(z[k].mean()) if web else float(z[k].reshape(8,32,2,3,2)[...,level-1,:].mean())
            use=lambda v:stats(v,1) if web else stats(v.mean(-1))
            for group in ['hi','lo']:
                for op in ['erase','rotate','reverse','shift','protected']:
                    p=group+'_'+op
                    for dose in ['raw','equal']:
                        if dose=='raw':
                            bad=p+'_bad';good=group+('_protected_good' if op=='protected' else '_erase_good')
                        else:
                            bad=p+'_b';good=p+'_g'
                        bd=val('new')-val(bad);gd=val('new')-val(good)
                        btv=num('tv_'+bad);gtv=num('tv_'+good)
                        if dose=='equal':assert abs(btv-gtv)<3.e-5
                        out.append(dict(**tag,level=level,group=group,op=op,dose=dose,bad_loss=bd.mean(),good_loss=gd.mean(),
                          bad_tv=btv,good_tv=gtv,bad_change=num('rm_'+bad),good_change=num('rm_'+good),
                          **use(bd-gd)))
    writecsv('dose.csv',out)
    for r in out:
        if r['group']=='hi' and r['level']==0 and r['dose']=='equal':
            print('web',r['reader'],r['step'],r['op'],*[round(r[x],5) for x in ['bad_tv','mean','l95','h95']])
def hook(a,s):
    src=np.load(maps(a,s));w=2 if a=='base' else 5
    kb={('mean'+g+str(w)):np.einsum('hi,hij->hj',src['mu'+str(w)],src[g+str(w)]) for g in ['hi','lo']}
    def gen(p,t,basis):
        basis.update({k:torch.tensor(v,device='cuda',dtype=torch.float32) for k,v in kb.items()})
        yield from directions2(p,t,basis)
    shares.directions=gen
if __name__=='__main__':
    shares.file=location
    shares.tables=tables2
    if len(sys.argv)>1:
        a=sys.argv[1];s=int(sys.argv[2])
        hook(a,s);shares.run(a,s)
    tables2()
