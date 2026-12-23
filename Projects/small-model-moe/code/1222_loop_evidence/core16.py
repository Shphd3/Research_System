"""Inner eight tokens, aligned other question and opposite occupation donors, fresh concept and position controls."""
from scale16 import applied,both
from product16 import sets,rel
from bridge import *
from qualify import select
def index(order,T,shift,core=True):
    pos=(97 if shift else 106)+order*11+int(core)*2
    p=pos[:,None,None,None]+torch.arange(8 if core else 11,device=order.device)
    assert int(p.max())<T
    return p.expand(-1,8,-1,-1)
def avg_fit(n,f,case):
    path=out/f'{case}_core_template.pt'
    if path.exists():return torch.load(path,weights_only=True,map_location='cuda')
    vals=[];ords=[]
    for k,p,y,o in sets(n,f,'action_0'):
        idx=index(o,137,False)
        z7=rel(p.att[7].gather(-1,idx));z8=rel(p.att[8].gather(-1,idx))
        vals.append(torch.stack([(z8.log()-z7.log()),z8],1));ords.append(2*o+torch.arange(len(o),device=o.device)%2)
    arr=torch.cat(vals);group=torch.cat(ords)
    result=torch.stack([arr[group==i].mean(0) for i in range(4)])
    torch.save(result,path)
    return result
def scorebatch(p,y,o,shift,templates,salt):
    i=torch.arange(len(o),device=p.z.device)
    ranges=[index(o,p.k.size(2),shift,is8) for is8 in (True,False)]
    z={};rr={}
    for t in (8,9):
        a=p.att[t];b=p.att[t-1]
        ref={8:p.r8,9:p.r9true}[t];old={8:p.r7,9:p.r8}[t]
        u=ranges[0]
        m=a.gather(-1,u).sum(-1,True)
        def swap(w,where=u):
            tail=rel(w.gather(-1,where))
            out=a.scatter(-1,where,tail*a.gather(-1,where).sum(-1,True))
            assert (out.sum(-1)-1).abs().max()<2.e-6
            return read(out,p.v)
        rx={'reuse':old,'old':swap(b),'fullslot':swap(b,ranges[1])}
        for key,mask in [('phrase',2),('other',1),('fact',8),('both',9)]:
            rx['a'+key]=swap(a[i^mask])
            rx['q'+key]=swap(att(p.q[t][i^mask],p.k,p.m8))
        rx['unif']=swap(torch.ones_like(a))
        rx['roll']=swap(a.scatter(-1,u,a.gather(-1,u).roll(4,-1)))
        for width in [2,4]:
            sh=(8//width,width)
            xx=a.gather(-1,u).unflatten(-1,sh)
            for tag,pi in [('old',rel(b.gather(-1,u).unflatten(-1,sh))),('avg',torch.ones_like(xx)/width)]:
                rr2=(pi*xx.sum(-1,True)).flatten(-2)
                rx[tag+str(width)]=read(a.scatter(-1,u,rr2),p.v)
        if t==8:
            average=templates[2*o+i%2]
            inside=rel(b.gather(-1,u))
            for key,pi in [('fixed',average[:,1]),('bias',(inside.log()+average[:,0]).softmax(-1))]:
                rx[key]=read(a.scatter(-1,u,pi*m),p.v)
            rx['sameV0']=torch.cat((rx['old'][...,:128],ref[...,128:]),-1)
            rx['sameF']=torch.cat((ref[...,:128],rx['old'][...,128:]),-1)
            ao=p.project(8,p.xn,rx['old']);move=p.ar-ao
            hs={}
            for key in ['aphrase','aother','afact','qphrase','qother','qfact','unif','roll','fixed','bias','random']:
                w=rnglike(move,32200+salt) if key=='random' else p.project(8,p.xn,rx[key])-ao
                h=p.z+ao+same(w,move)
                hs['match'+key]=h+p.ffn(8,h,p.s)
            for key,h in p.finish_many(hs).items():rr['8'+key]=h
        for group in chunks(rx,7):
            for k,h in applied(p,group,t).items():rr[str(t)+k]=h
        z[str(t)+'mass']=m[:,:,0,0]
        z[str(t)+'conditional']=rel(a.gather(-1,u))[:,:,0]
        if t==8:
            z['7mass']=b.gather(-1,u).sum(-1)[:,:,0]
            z['7conditional']=rel(b.gather(-1,u))[:,:,0]
    rr.update(A=p.h9,skip9=p.h8,skip8=p.finish(p.z),keep7=both(p))
    for k,h in rr.items():z['out_'+k]=select(p,h,y)
    return npdict(z)
def run(n,f,case,tag,tpl):
    file=out/f'{case}_core_{tag}.npz'
    if file.exists():return
    mode=tag.split('_')[0]
    if mode.endswith('shift'):
        a=next(csv.DictReader(open(log/f'{case}_{mode}_gate.csv')))
        assert a['level']=='strong' and a['selective']=='True'
    a=[]
    for k,p,y,o in sets(n,f,tag):
        a.append(scorebatch(p,y,o,mode.endswith('shift'),tpl,k))
        if k%384==0:print(case,tag,k,peak(),flush=True)
    z=merge(file,a)
    ref=np.load(out/f'{case}_native_{tag}.npz')
    assert abs(z['out_A'][:,:8]-ref['answer'][:,:8]).mean()<.001
    print('DONE',case,tag,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case);a=avg_fit(n,f,case)
        for tag in sys.argv[2:]:run(n,f,case,tag,a)

