"""Control for QK and V dose in the E07 fixed-field retrieval experiment."""
from word_fit import *
from local_records import stage
SPECS=[(reg,sep,.48,v,g,h) for reg,v,g,h in [('read',.12,20.,1.),('all',.48,20.,20.)] for sep in ['shared','QK','V','QKV']]+[('low','shared',.48,.12,10.,1.)]
def control():
    rules=rates([('shared',q,v) for _,_,q,v,_,_ in SPECS])
    for j,(reg,block,q,v,g,h) in enumerate(SPECS):
        for b in 'QKV':
            rules[b][1][j]=h if b=='V' else g
            rules[b][2][j]=b in block
    return rules
def record(path,p,step,key):
    torch.save(dict(parameters=p,conditions=SPECS,step=step,targets=step*N,optimizer='SGD-no-momentum',
      seed=key,counter=step+1,batch=N,lr_rule='schema: profile, split, etaQK, etaV, multQKtail, multVtail',rep='fixed'),path)
def verify(out,p,tr):
    r=control();x=split(p,len(SPECS));key=17310
    b=draw(tr,key,1,N);y,l,_=advance(tr,b,x,r)
    assert (l.max()-l.min())<1e-6
    s={a:q[None].detach().requires_grad_() for a,q in p.items()}
    a=scores(tr,b,s).softmax(-1);L=loss(a,s['V'],b)
    grads=[torch.autograd.grad((L*mask).mean(),list(s.values()),retain_graph=True) for mask in [b['k']==0,b['k']>0]]
    err=[]
    for j,(reg,block,q,v,g,h) in enumerate(SPECS):
        for i,what in enumerate(p):
            c,t=[z[i][0] for z in grads]
            lr,m=(v,h) if what=='V' else (q,g)
            for f in [0,1]:
                u=([c,m*t][f] if what in block else c+m*t)
                d=y[what][j,f]-(p[what]-lr*u)
                err.append(float(d.abs().max()))
    assert max(err)<1e-5,err
    record(out/'check.pt',y,1,key)
    z=torch.load(out/'check.pt',map_location='cuda',weights_only=False);assert z['conditions']==SPECS
    a=advance(tr,draw(tr,key,2,N),y,r)[0];b=advance(tr,draw(tr,z['seed'],z['counter'],N),z['parameters'],control())[0]
    diff=max(float((a[k]-b[k]).abs().max()) for k in b);assert diff<1e-6
    dump(out/'checked.json',dict(first=max(err),reload=diff,draws=N,keys=list(p),compared=len(err)))
def trial(out,p,tr,ts,board,key,n):
    out.mkdir();r=control();x=split(p,len(SPECS));history=[];losses=[];counts=[]
    t0=time.time()
    for t in range(n+1):
        history.append(inspect_groups(routed(ts,board,x,r,True),NC,EACH))
        if t in [100,1000]:record(out/f'step{t}.pt',x,t,key)
        if t==n:break
        b=draw(tr,key,t+1,N);x,l,_=advance(tr,b,x,r)
        losses.append(l);kinds=torch.where(b['k']>0,1+(b['k']-1)*12+b['p'],0)
        counts.append(torch.zeros(25,device='cuda').scatter_add_(0,kinds,torch.ones_like(kinds,dtype=torch.float32)))
    h,l,c=[torch.stack(m).cpu().numpy() for m in (history,losses,counts)]
    assert np.isfinite(h).all() and np.isfinite(l).all() and (c.sum(1)==N).all()
    np.savez_compressed(out/'scores.npz',history=h,train=l,counts=c)
    record(out/'final.pt',x,n,key)
    def logall(local):
        for j,(reg,sep,q,v,g,k) in enumerate(SPECS):
            label=reg+'_'+sep
            code_events(local,l[:,j],q,N,label=label,extra={'updates/lr_QK_tail':q*g,'updates/lr_V_tail':v*k,'updates/lr_V_main':v})
            code_check(local,label,n,N)
    stage(out,logall)
    dump(out/'conditions.json',dict(spec=SPECS,seed=key,steps=n,batch=N,scores=sha(out/'scores.npz'),params=sha(out/'final.pt'),seconds=time.time()-t0))
    note(key,'done',n,'seconds',time.time()-t0)
def run(folder,checkonly=False):
    d=WORK/folder;d.mkdir();seed(17310)
    root=WORK/'wordsWarm1'
    choice=next(y for y in json.load(open(root/'result.json'))['all'] if y['rep']=='fixed')['accepted']['row']
    file=root/'fixed'/'accepted.pt'
    z=torch.load(file,map_location='cuda',weights_only=False)
    assert z['source']==sha(WORK/'field2/bank.npz')
    p={b:y[choice] for b,y in z['model'].items()}
    a=Table('fixed','train');t=Table('fixed','test')
    board=t.panel(17240,nc=NC,each=EACH)
    orig=WORK/'wordsFixed1/test_cases.npz'
    with np.load(orig) as ref:
        assert all(np.array_equal(v.cpu().numpy(),ref[k]) for k,v in board.items())
    verify(d,p,a)
    dump(d/'start.json',dict(device=torch.cuda.get_device_name(),spec=SPECS,accepted=sha(file),index=choice,eval_same=sha(orig),src=sha(Path(__file__))))
    if checkonly:
        trial(d/'smoke',p,a,t,board,17311,3)
        return
    for key in range(17321,17329):trial(d/str(key),p,a,t,board,key,2000)
    dump(d/'done.json',dict(steps=2000,targets=2000*N,trials=8,spec=SPECS))
if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2)
