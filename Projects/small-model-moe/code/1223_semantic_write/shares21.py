"""S6 use of a direction vs need to refresh its coefficients. Fixed one reader."""
from edits21 import *
from strength21 import install
from statcommon import hit,stats,writecsv,bootw
from geom21 import ov,calc
from scipy.stats import rankdata

def file(a,s,t,ds):
    return J/f'share_{key(a,s)}_{t}_{ds}.npz'
def directions(p,t,basis):
    w=2 if t<4 else 5
    q=p.q[t]
    mask=p.m[t][None,None]
    x,f=p.mem[w];k=rep(x)
    old=rep(p.mem[w-1][0])
    v=rep(torch.cat((p.v[0],f),-1))
    ref=q@k.transpose(-1,-2)/math.sqrt(128)
    stale=q@old.transpose(-1,-2)/math.sqrt(128)
    r=soft(ref,mask);b=soft(stale,mask)
    new=p.suffix({t:p.mem[w]})
    before=p.suffix({t:(p.mem[w-1][0],f)})
    move=totalvar(r,b)
    yield 'new',new,move,torch.linalg.vector_norm((r-b)@v,dim=-1)
    yield 'old',before,move,torch.linalg.vector_norm((r-b)@v,dim=-1)
    if w==2:assert torch.equal(new,p.true)
    assert p.t<=256 and torch.isfinite(r).all()
    def change(label,src,srca,sc):
        a1=soft(sc,mask)
        delta=(a1-srca)@v
        p.delta=delta
        out=p.editall({t:(src,f)})
        return label,out,totalvar(a1,srca),torch.linalg.vector_norm(delta,dim=-1)
    for tag,baseline,sc,prob,step in [
        ('erase',x,ref,r,k),
        ('keepold',x,ref,r,k-old),
        ('repair',p.mem[w-1][0],stale,b,old-k)]:
        sims={}
        for j in ('hi','lo','prj','rnd'):
            u=basis[j+str(w)].repeat_interleave(2,dim=0)
            dif=(matproj(q,u)@step.transpose(-1,-2))/math.sqrt(128)
            d=change(tag+'_'+j,baseline,prob,sc-dif)
            if j in ('hi','lo'):sims[j]=(dif,d[2])
            yield d
        goal=torch.minimum(sims['hi'][1],sims['lo'][1])
        for j in ('hi','lo'):
            prob1,al=fit_tv(sc,sims[j][0],mask,prob,goal)
            tv=totalvar(prob1,prob)
            err=(tv-goal).abs().max().item()
            assert err<3.e-5,err
            delta=(prob1-prob)@v
            p.delta=delta
            out=p.editall({t:(baseline,f)})
            yield tag+'_match_'+j,out,tv,torch.linalg.vector_norm(delta,dim=-1)

def evaluate(n,ref,a,s,t,ds):
    dest=file(a,s,t,ds)
    if dest.exists():return
    basis={k:torch.tensor(v,device='cuda',dtype=torch.float32) for k,v in np.load(maps(a,s)).items() if k.startswith(('hi','lo','prj','rnd'))}
    data={};metrics={};w=2 if t<4 else 5
    if ds=='web':
        src=J.parent/'1223_write_mechanism/fresh.npz'
        assert sha(src)==json.load(open(G/'web_assets.json'))['assets'][-1]['identity']['file_sha256']
        ids=gpu(np.load(src)['ids']);assert ids.shape==(256,129)
        batches=(np.arange(j,j+32) for j in range(0,256,32))
        align=[]
    else:
        task=Tasks('questions')
        assert path(a,s,'questions').exists()
        batches=task.batches()
    guard=[]
    start=time.monotonic()
    for i,b in enumerate(batches):
        if ds=='web':x=ids[b,:-1]
        else:x=b.x
        p=Replay(n,x)
        if not i:
            e=(p.true-ref(n,x)).abs().max().item()
            guard.append(e);assert e<1.e-4
            p.delta=p.true.new_zeros((len(x),8,p.t,256))
            assert torch.equal(p.editall({t:p.mem[w]}),p.suffix({t:p.mem[w]}))
        if ds=='web':
            comp=[calc(pct(p.mem[l][0][:,:,:96,:]).astype('d')) for l in [w-1,w]]
            align.append(np.stack([ov(comp[0][typ],comp[1][typ]).mean(1) for typ in ['raw','center']],1))
        for field,h,tv,rm in directions(p,t,basis):
            if ds=='web':
                pred=n.head(n.nf(h[:,-32:])).float().log_softmax(-1)
                u=pred.gather(-1,ids[b,97:,None]).squeeze(-1).cpu().numpy()
                data.setdefault(field,np.empty((256,32)))[b]=u
                for m,z in [('tv_',tv),('rm_',rm)]:
                    metrics.setdefault(m+field,np.empty(256))[b]=pct(z[:,:,-32:].mean((1,2)))
            else:
                out=data.setdefault(field,task.empty())
                np.add.at(out,b.targets,b.score(n,h))
                for m,z in [('tv_',tv),('rm_',rm)]:
                    # Last question row, duplicated candidate histories not counted twice.
                    metric=metrics.setdefault(m+field,np.empty(len(task.r)))
                    metric[b.idx]=pct(z.transpose(1,2)[b.ii,b.end].mean(1))
        del h,p,tv,rm
        if i%5==0:print(a,s,t,ds,i,round(time.monotonic()-start,1),flush=True)
    if ds=='web':
        aux={'align':np.concatenate(align)}
        if a=='full':
            z=np.load(J/f'web_{s}.npz')
            assert np.max(abs(-data['new']-(z['ref']+z['6_dn_KF'])))<1.e-4
    else:
        aux=task.meta()
        data={k:v.reshape(-1,2) for k,v in data.items()}
        m=task.ptr[task.ptr[:,2]==0]
        ix=m[np.argsort(m[:,1]),0]
        metrics={k:v[ix] for k,v in metrics.items()}
        ref0=np.load(path(a,s,'questions') if a=='base' else J/f'h3_full_{s:06}_6_questions_plain.npz')
        guard.append(np.abs(data['new']-ref0['lp' if a=='base' else 'KF5']).max())
        if a=='full':guard.append(np.abs(data['old']-ref0['K4F5']).max())
        assert max(guard)<1e-4,guard
    assert all(np.isfinite(z).all() for z in [*data.values(),*metrics.values()])
    save(dest,dict(**data,**metrics,**aux,guard=guard))
    print('stored',dest.name,guard,round(time.monotonic()-start,2),flush=True)

def gen():
    for a,s,t in [('base',61036,2),('base',61036,3),('full',3000,6),('full',6000,6)]:
        for ds in ['web','questions']:
            path0=file(a,s,t,ds)
            if not path0.exists():continue
            z=np.load(path0)
            yield dict(model=a,step=s,reader=t,panel=ds),z

def corr(x,y):
    idx=np.random.default_rng(1223).integers(256,size=(5000,256))
    idx=np.vstack([np.arange(256),idx])
    def scale(x):
        r=rankdata(x[idx],axis=1);r-=r.mean(1,keepdims=True)
        return r/np.linalg.norm(r,axis=1,keepdims=True)
    r=(scale(x)*scale(y)).sum(-1)
    return dict(n=256,rho=r[0],l95=np.quantile(r[1:],.025),h95=np.quantile(r[1:],.975))

def tables():
    rows=[];predict=[]
    for tag,z in gen():
        web=tag['panel']=='web'
        keys=[k for k in z if k.startswith(('old','new','erase','keepold','repair'))]
        if web:
            cost=(z['new']-z['old']).mean(-1)
            for met,feat in [('1-O',1-z['align'][:,0]),('1-C',1-z['align'][:,1]),('tv',z['tv_new']),('change',z['rm_new'])]:
                predict.append(dict(**tag,metric=met,input_mean=feat.mean(),cost=cost.mean(),**corr(feat,cost)))
        for level in ([0] if web else [1,2,3]):
            get=(lambda k:z[k].mean(-1)) if web else (lambda k:margin(z,k)[...,level-1])
            def num(k):return float(z[k].mean()) if web else float(z[k].reshape(8,32,2,3,2)[...,level-1,:].mean())
            vals={q:get(q) for q in keys}
            use=lambda x:stats(x,1) if web else stats(x.mean(-1))
            def emit(k,x,move,delta):
                rows.append(dict(**tag,level=level,action=k,**use(x),absmean=np.abs(x).mean(),tv=move,dr=delta))
            emit('update',vals['new']-vals['old'],num('tv_new'),num('rm_new'))
            for act in ['erase','keepold','repair']:
                usevals={}
                for k in ['hi','lo','prj','rnd','match_hi','match_lo']:
                    target=act+'_'+k
                    v=vals[target]
                    diff=v-vals['old'] if act=='repair' else vals['new']-v
                    usevals[k]=diff
                    emit(target,diff,num('tv_'+target),num('rm_'+target))
                for m in ['','match_']:
                    emit(act+'_'+m+'gap',usevals[m+'hi']-usevals[m+'lo'],
                        num('tv_'+act+'_'+m+'hi')-num('tv_'+act+'_'+m+'lo'),
                        num('rm_'+act+'_'+m+'hi')-num('rm_'+act+'_'+m+'lo'))
    writecsv('shares.csv',rows);writecsv('shares_signal.csv',predict)
    for r in rows:
        if r['level'] in (0,3) and r['action'] in ('update','keepold_match_gap','erase_match_gap','repair_match_gap'):
            print(r['step'],r['reader'],r['level'],r['action'],*[round(r[k],5) for k in ['mean','l95','h95']],flush=True)

@torch.no_grad()
def run(a,s):
    init();install()
    n,f=load(a,s)
    for t in ([2,3] if a=='base' else [6]):
        for ds in ['web','questions']:evaluate(n,f,a,s,t,ds)
if __name__=='__main__':
    if len(sys.argv)>1:run(sys.argv[1],int(sys.argv[2]))
    tables()
