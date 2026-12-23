"""Strong single-reader diagnostics. Operate on selected query rows to stem keys only."""
from edits21 import *
from statcommon import hit,pack,stats,writecsv
def make(p,b,t,dirs,last):
    q=p.q[t]; k=rep(p.mem[t][0])
    v=rep(torch.cat([p.v[0],p.mem[t][1]],-1))
    row=torch.arange(q.shape[-2],device='cuda')[None,:]
    stem=(row<b.stem[:,None])[:,None,None,:]
    target=(row==b.end[:,None] if last else (row>=b.stem[:,None]))[:,None,:,None]
    active=target&stem
    m=p.m[t][None,None]
    sc=q@k.transpose(-1,-2)/math.sqrt(128)
    a=soft(sc,m)
    end=((row==b.end[:,None])[:,None,:,None])
    d=[]
    for key in ('hi','lo'):
        u=dirs[key+str(t)].repeat_interleave(2,0)
        d.append((matproj(q,u)@k.transpose(-1,-2)/math.sqrt(128))*active)
    shifted=[soft(sc-r,m) for r in d]
    tvs=[totalvar(a,x) for x in shifted]
    goal=torch.minimum(*tvs)
    # clamp to 0 only for rows with no legal stem to alter
    for j,key in enumerate(['hi','lo']):
        adj,alph=fit_tv(sc,d[j],m,a,goal)
        assert (totalvar(a,adj)-goal).abs().max().item()<3e-5
        yield key+'_max',adj,a,v,active
        if not last:yield key+'_off',shifted[j],a,v,active
    blocked=soft(sc,m&~active)
    assert (blocked*active).abs().max().item()==0
    yield 'mask',blocked,a,v,active
def edit(p,b,t,z):
    p.delta=z
    return p.editall({t:p.mem[t]})
def install():
    code=textwrap.dedent(inspect.getsource(Replay.suffix))
    line='        y=(native_sdpa if t else softcap_sdpa)(q,kk,values,self.m[t])'
    assert code.count(line)==1
    ctx=dict(Replay.suffix.__globals__)
    exec(code.replace(line,line+'\n        if t==start:y=y+self.delta'),ctx)
    Replay.editall=ctx['suffix']
def execute(n,f,a,s,t):
    out=J/f'strength_{key(a,s)}_{t}.npz'
    if out.exists():return
    basis={k:torch.tensor(v,dtype=torch.float32,device='cuda') for k,v in np.load(maps(a,s)).items() if k.startswith(('hi','lo'))}
    task=Tasks('questions');buf={};mv={}
    orig=np.load(path(a,s,'questions'))['lp']
    for i,b in enumerate(task.batches()):
        p=Replay(n,b.x)
        if i==0:
            check=f(n,b.x)
            assert (check-p.true).abs().max().item()<1.e-4
            assert torch.equal(edit(p,b,t,p.q[t].new_zeros((len(b.x),8,p.t,256))),p.true)
        def score(k,y):
            u=buf.setdefault(k,task.empty())
            np.add.at(u,b.targets,b.score(n,y))
        score('ref',p.true)
        for last in [True,False]:
            for nm,z,w,v,m in make(p,b,t,basis,last):
                tag=('end_' if last else 'all_')+nm
                d=(z-w)@v
                assert torch.isfinite(d).all() and d.masked_select(~m.any(-1,keepdim=True)).abs().max().item()==0
                score(tag,edit(p,b,t,d))
                tv=totalvar(z,w)
                u=mv.setdefault('tv_'+tag,np.empty(len(task.r)))
                u[b.idx]=pct(tv.transpose(1,2)[b.ii,b.end].mean(1))
        if i%8==0:print(t,i,flush=True)
    buf={k:v.reshape(-1,2) for k,v in buf.items()}
    assert abs(buf['ref']-orig).max()<1.e-4
    ix=task.ptr[task.ptr[:,2]==0];mrow=ix[np.argsort(ix[:,1]),0]
    save(out,dict(**buf,**{k:v[mrow] for k,v in mv.items()}))
def tables():
    rows=[]
    for t in [1,2]:
        f=J/f'strength_base_061036_{t}.npz'
        if not f.exists():continue
        z=np.load(f)
        base=margin(z,'ref')
        for tag in [k for k in z if not k.startswith('tv_') and k!='ref']+['end_gap_max','all_gap_max','all_gap_off']:
            p=tag.replace('gap','hi')
            x=margin(z,p)
            y=margin(z,tag.replace('gap','lo')) if 'gap' in tag else base
            v=y-x
            for g in range(3):
                q=v[...,g]
                rows.append(dict(layer=t,action=tag,level=g+1,tv_end=pack(z['tv_'+p])[...,g].mean(),
                  **stats(q.mean(-1)),absd=abs(q).mean(),acc_base=hit(y[...,g]).mean(),acc_edited=hit(x[...,g]).mean()))
    if rows:writecsv('stronger.csv',rows)
@torch.no_grad()
def run():
    init();install()
    n,f=load('base',61036)
    for t in (2,1):execute(n,f,'base',61036,t)
    tables()
if __name__=='__main__':run()
