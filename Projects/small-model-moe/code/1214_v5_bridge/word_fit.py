"""Matrix-only E07 head fitted on visible-field natural representations and independent codes."""
from word_task import *
import itertools
MODES={'unified':'','shared':'','reweight':'','QK':'QK','V':'V','all':'QKV','noBoost':'QKV','Vhalf':'QKV','hash':'QKV'}
RATES=[.03,.12,.48];W=100
NC=1024;EACH=64
def rates(spec):
    # Every shared coordinate is synchronized after adding both averages with the same global denominator.
    out={}
    def a(arr,dtype):return torch.as_tensor(arr,dtype=dtype,device='cuda')[:,None,None]
    for b in 'QKV':
        lr=[];mul=[];flag=[]
        for name,lq,lv in spec:
            u=b in MODES[name]
            r=lq if b!='V' else lv
            boost=(u and name!='noBoost') or name=='reweight'
            lr.append(r);flag.append(u)
            mul.append((20. if boost else 1.)*(.5 if b=='V' and name=='Vhalf' else 1.))
        out[b]=[a(lr,torch.float32),a(mul,torch.float32),a(flag,torch.bool)]
    out['random']=a([tag=='hash' for tag,*_ in spec],torch.bool)
    return out
def routed(tab,b,par,rule,evalmode):
    n=len(par['Q']);l=len(b['qid'])
    side=torch.where(rule['random'],b['route'][None,:,None],(b['k']>0).long()[None,:,None])
    # Matrix products cover all visible query / record strings, then select exactly the 32 presented rows.
    inp=b['sel'][None]+side*(192*400)
    sc=score_matrix(tab,par)
    a=sc.reshape(n,-1).gather(1,inp.reshape(n,-1)).reshape(n,l,32).softmax(2)
    if evalmode:
        hit=a.gather(2,b['y'][None,:,None].expand(n,-1,1)).squeeze(2)
        diag=par['V'].diagonal(dim1=2,dim2=3).mean(-1).gather(1,side.squeeze(-1))
        norm=par['V'].square().sum((2,3)).div(32).gather(1,side.squeeze(-1))
        R=.5*(1.-2*diag*hit+norm*a.square().sum(2))
        return torch.stack([R,(a.argmax(2)==b['y']).float(),hit],dim=2)
    z=b['z'];target=z[torch.arange(l,device='cuda'),b['y']]
    r=torch.einsum('anc,ncd->and',a,z)
    out=torch.where(side.bool(),r@par['V'][:,1],r@par['V'][:,0])
    return .5*(out-target).square().mean((1,2)),side.float().mean((1,2))
def advance(tab,b,par,rule):
    x={k:v.detach().requires_grad_() for k,v in par.items()}
    l,load=routed(tab,b,x,rule,False)
    g=torch.autograd.grad(l.sum(),list(x.values()))
    p={}
    for (k,z),dy in zip(par.items(),g):
        lr,m,flag=rule[k]
        new=z[:,0]-lr*(dy[:,0]+m*dy[:,1])
        p[k]=torch.stack((torch.where(flag,z[:,0]-lr*dy[:,0],new),
                   torch.where(flag,z[:,1]-lr*m*dy[:,1],new)),1)
    return p,l.detach(),load
def split(p,n):
    return {b:x.detach().clone().view(1,1,*x.shape).repeat(n,2,1,1) for b,x in p.items()}
def save(path,p,spec,t,key,rep):
    torch.save(dict(parameters=p,conditions=spec,step=t,targets=t*N,optimizer='SGD-no-momentum',rep=rep,
        seed=key,counter=t+1,batch=N,lr_rule='20x on separated tails or all reweight, except noBoost, Vhalf tail V x10'),path)
def check(par,tr,dst):
    dst.mkdir()
    key=17113;b=draw(tr,key,1,N)
    spec=[(tag,.03,.03) for tag in ('shared','QK','all','V','hash')]
    p=split(par,len(spec));r=rates(spec)
    single={name:x[None].detach().requires_grad_() for name,x in par.items()}
    a=scores(tr,b,single).softmax(-1)
    L=loss(a,single['V'],b)
    grad=torch.autograd.grad(L.mean(),list(single.values()),retain_graph=True)
    tail=torch.autograd.grad((L*(b['k']>0)).mean(),list(single.values()))
    x,l,_=advance(tr,b,p,r)
    assert abs(l.max()-l.min())<1e-6
    assert torch.max(abs(routed(tr,b,p,r,True)-exact(a,single['V'],b)))<1e-6
    e=[]
    for name,g,h in zip(par,grad,tail):
        e.append(float(torch.norm(x[name][0,0]-par[name]+.03*g[0])/torch.norm(.03*g[0])))
        assert torch.allclose(x[name][2,1],par[name]-.6*h[0],atol=1e-6)
        assert torch.equal(x[name][0,0],x[name][0,1])
        assert (name=='V')==torch.equal(x[name][1,0],x[name][1,1])
    assert max(e)<.002,e
    save(dst/'check.pt',x,spec,1,key,tr.rep)
    y,ll,_=advance(tr,draw(tr,key,2,N),x,r)
    t=torch.load(dst/'check.pt',map_location='cuda',weights_only=False)
    q,lr,_=advance(tr,draw(tr,t['seed'],t['counter'],N),t['parameters'],rates(t['conditions']))
    diff=max(float(abs(q[k]-y[k]).max()) for k in y)
    assert diff<1.e-6 and t['targets']==N,diff
    code_events(dst,[float(l[0])],.03,N,label='smoke')
    code_events(dst,[float(lr[0])],.03,N,label='smoke',start=1)
    code_check(dst,'smoke',2,N)
    dump(dst/'verify.json',dict(same_grad=e,lossdiff=float(abs(lr-ll).max()),max_reload=diff,initial_scalar=float(l[0]),n=2))
def path_run(out,par,tr,dev,panel,spec,key,steps):
    out.mkdir()
    p=split(par,len(spec));r=rates(spec)
    history=[];loss=[];load=[];counts=[]
    t0=time.time()
    for t in range(steps+1):
        history.append(inspect_groups(routed(dev,panel,p,r,True),NC,EACH))
        if t in (100,1000,4000):save(out/f'step{t}.pt',p,spec,t,key,tr.rep)
        if t==steps:break
        b=draw(tr,key,t+1,N)
        p,l,q=advance(tr,b,p,r)
        loss.append(l);load.append(q)
        kinds=torch.where(b['k']>0,1+(b['k']-1)*12+b['p'],0)
        counts.append(torch.zeros(25,device='cuda').scatter_add_(0,kinds,torch.ones_like(kinds,dtype=torch.float32)))
        if (t+1)%1000==0:
            assert torch.isfinite(l).all()
            note(out.name,t+1,float(l[0]),'elapsed',round(time.time()-t0,2))
    line,y,frac,c=[torch.stack(z).cpu().numpy() for z in (history,loss,load,counts)]
    assert np.isfinite(line).all() and np.isfinite(y).all() and (c.sum(1)==N).all()
    np.savez_compressed(out/'scores.npz',history=line,train=y,load=frac,counts=c)
    for j,(tag,q,v) in enumerate(spec):
        label=tag+'_'+str(q)+'_'+str(v)
        extra={f'updates/lr_{b}_tail_or_hash':float(r[b][0][j,0,0]*r[b][1][j,0,0]) for b in 'QKV'}
        from local_records import stage
        def report(local):
            code_events(local,y[:,j],q,N,label=label,extra=extra|{'updates/lr_V_main':v})
            code_check(local,label,steps,N)
        stage(out,report)
    save(out/'final.pt',p,spec,steps,key,tr.rep)
    dump(out/'conditions.json',dict(spec=spec,steps=steps,seed=key,representation=tr.rep,split=dev.split,wall=time.time()-t0,
        batch=N,targets=steps*N,counts=c.sum(0).tolist(),load=frac.mean(0).tolist(),sha=sha(out/'scores.npz'),state=sha(out/'final.pt')))
    return line
def guard(history):
    u=history[:,0,0];v=history[:,0,1]
    return max(float((u-u[0]).max())-.005,float((v[0]-v).max())-.01,float(u[0])-.01,.99-float(v[0]),0)
def grade(line,spec):
    results=[]
    for j,(tag,q,v) in enumerate(spec):
        h=line[:,j]
        over=guard(h)
        mx=h[:,1:,0].max(1)
        valid=np.where(np.convolve((mx<=.01).astype(int),np.ones(W,int),'valid')==W)[0]
        hit=int(valid[0]) if len(valid) else 0
        results.append(dict(tag=tag,qk=q,v=v,over=over,firstwin=hit,finalmax=float(mx[-W:].mean()),public=float(h[-1,0,0])))
    return results
def decide(rows):
    chosen=[];audit={}
    for tag in ('unified','shared','reweight','QK','V','all'):
        opts=[z for z in rows if z['tag']==tag or (tag=='unified' and z['tag']=='shared' and z['qk']==z['v'])]
        r=min(opts,key=lambda z:(z['over'],z['firstwin'] or 1e9,z['finalmax'],z['qk']+z['v']))
        audit[tag]=r
        chosen.append((tag,r['qk'],r['v']))
    for tag in ('noBoost','Vhalf','hash'):chosen.append((tag,audit['all']['qk'],audit['all']['v']))
    return dict(grid=audit,conditions=chosen)
def calibrate(p,rep,dst):
    out=[];mats={}
    for n,key in zip(FAMILY,[17130,17103,17140,17150]):
        tab=Table(rep,n);b=tab.panel(key,nc=NC,each=EACH)
        for ablation in ([None,'surname','role','job'] if rep!='last' else [None]):
            a=scores(tab,b,p,ablation).softmax(-1)
            h=inspect_groups(exact(a,p['V'],b),NC,EACH).cpu().numpy()
            mats[n+'_'+str(ablation)]=h
            for j,x in enumerate(h[0]):out.append(dict(split=n,drop=ablation if ablation else 'none',group=j,risk=x[0],correct=x[1],mass=x[2]))
        if n=='test':
            save={k:y.cpu().numpy() for k,y in b.items()}
            np.savez_compressed(dst/'test_cases.npz',**save)
    fcsv(dst/'initial.csv',out)
    np.savez_compressed(dst/'initial.npz',**mats)
def run(base,folder,checkonly=False):
    d=WORK/folder;d.mkdir();seed(17111)
    source=WORK/base
    meta=json.load(open(source/'result.json'));rep=meta['primary'];assert rep
    z=next(x for x in meta['all'] if x['rep']==rep)['accepted']['row']
    arg=source/rep/'accepted.pt';model=torch.load(arg,map_location='cuda',weights_only=False)
    assert model['source']==sha(WORK/'field2/bank.npz')
    p={b:y[z] for b,y in model['model'].items()}
    tr,dev,test=[Table(rep,n) for n in FAMILY[:3]]
    check(p,tr,d/'smoke')
    dump(d/'inputs.json',dict(acquired=sha(arg),source=sha(Path(__file__)),warm=sha(Path(__file__).with_name('word_task.py')),
        rep=rep,selected=z,device=torch.cuda.get_device_name()))
    if checkonly:return
    calibrate({k:y[None] for k,y in p.items()},rep,d)
    panel=dev.panel(17103,nc=NC,each=EACH);selections=[]
    for tag in ('shared','reweight','QK','V','all'):
        config=[(tag,q,v) for q,v in itertools.product(RATES,RATES)]
        history=path_run(d/('dev_'+tag),p,tr,dev,panel,config,17110,2400)
        selections+=grade(history,config)
    fcsv(d/'search.csv',selections)
    decision=decide(selections)
    dump(d/'selected.json',decision)
    note('selected',decision['conditions'])
    panel=test.panel(17140,nc=NC,each=EACH)
    for key in range(17121,17129):
        path_run(d/str(key),p,tr,test,panel,decision['conditions'],key,8000)
    dump(d/'done.json',dict(steps=8000,per_arm=N*8000,num_seeds=8,arms=9,rep=rep))
if __name__=='__main__':run(sys.argv[1],sys.argv[2],len(sys.argv)>3)
