from eval22 import *
from runner21 import Tasks
def old(n,f):
    task=Tasks('questions');y=task.empty()
    for b in task.batches():np.add.at(y,b.targets,b.score(n,f(n,b.x)))
    old=np.load(TOP/'1223_semantic_write/p0_base_061036_questions_plain_hold.npz')['lp'].reshape(512,3,2,2)
    same=y.reshape(old.shape)
    err=np.max(abs(old-same));print('E21 same layout max',err)
    assert err<1e-4
    here=np.load(W/'hold_native.npz')['lp'][:,[0,2]];prev=old[:,[0,2]]
    print('diff shape count,max',np.sum(abs(prev-here)>1e-4),prev.size,np.max(abs(prev-here)))
    m=lambda r:(r[:,:,:,0]-r[:,:,:,1]).mean(2)
    print('native decisions changed',np.count_nonzero((m(here)>0)!=(m(prev)>0)))
def webcheck(n,f,mod):
    z=np.load(W/'web.npz');ids=gpu(np.load(W/'pages.npy')[:32]);p=Replay(n,ids[:,:-1])
    x,d=pack(p);u=mod.z['U'][:,:,:8].double()
    P=u@u.transpose(1,2);par=d.double()@P
    print('orthogonality',float((P@P-P).abs().max()))
    k=x[...,:128].double()
    for name,delta in [('D',d),('A',0.),('B',par),('C',d.double()-par)]:
        kk=rot(p,(k+delta).float())
        if name=='A':kk=p.mem[1][0]
        r=read(p,kk,p.mem[2][1])
        q=p.q[3].double()
        a=((q@rep(kk.double()).transpose(2,3))/math.sqrt(128)).masked_fill(~p.m[3],-torch.inf).softmax(-1)
        ff=rep(torch.cat([p.v[0],p.mem[2][1]],-1))
        err=(a@ff.double()-r).abs().max().item()
        assert err<1e-4
        if name in ('A','D'):
            h=p.suffix({3:(kk,p.mem[2][1])})
            L=-n.head(n.nf(h[:,-32:])).log_softmax(-1).gather(-1,ids[:,-32:,None]).squeeze(-1)
            print('direct K replay',name,float((L-gpu_32(z[name][:32])).abs().max()))
            assert np.max(abs(L.cpu().numpy()-z[name][:32]))<1e-4
        print('manual attention',name,err)
    for k in z.files:assert np.isfinite(z[k]).all()
    assert np.max(abs(z['k_B']+z['k_C']-z['k_A'])/z['k_A'])<1e-5
def gpu_32(a):return torch.tensor(a,device='cuda')
def stem(n,ds):
    out=[]
    for st in range(0,len(ds),96):
        r=[enc(x) for x in ds[st:st+96]]
        t=max(map(len,r));t+=t%2;inp=gpu([v+[50256]*(t-len(v)) for v in r])
        p=Replay(n,inp);m=torch.arange(t,device='cuda')[None]<gpu(list(map(len,r)))[:,None]
        x,d=pack(p)
        out.append(torch.cat([x[...,:128],d],-1).transpose(1,2)[m])
    return torch.cat(out).transpose(0,1)
def geom(n,mod):
    a=[v['text'] for v in rows('base')]
    stripped=[v.removeprefix('Give an example involving ')[:-1] for v in a[::2]]
    assert all(s.removeprefix('How would you describe ')[:-1]==t for s,t in zip(a[1::2],stripped))
    ua,ub=[basis(stem(n,g)[:,:,:128])[0][:,:,:8] for g in (stripped[:256],stripped[256:])]
    b=stem(n,[r['text'] for r in rows('new')])
    k,d=b.split(128,-1);k=k-k.mean(1,keepdim=True)
    u=mod.z['U'][:,:,:8];h=basis(stem(n,stripped)[:,:,:128])[0][:,:,:8]
    # web coverage using the same 512 prefixes
    g=[]
    for x in gpu(np.load(W/'pages.npy')).split(32):
        p=Replay(n,x[:,:-1]);v,dw=pack(p);g.append(flat(torch.cat([v[...,:128],dw],-1)))
    wk,wd=torch.cat(g,1).split(128,-1)
    wk=wk-wk.mean(1,keepdim=True)
    out=[]
    for tag,mat in [('original',u),('stripped',h)]:
        for j in range(4):
            def cap(k):return float((k[j]@mat[j]).square().sum()/k[j].square().sum())
            out.append(dict(basis=tag,head=j,subject_strip=float((ua[j].T@ub[j]).square().sum()/8),align_original=float((mat[j].T@u[j]).square().sum()/8),new_K1=cap(k),new_delta=cap(d),web_K1=cap(wk),web_delta=cap(wd)))
    csvout('geo_audit',out)
def cases():
    records=rows('new');a=np.load(W/'new_native.npz')['lp']
    q=[]
    for j,z in enumerate(records):
        lab=a[j,3];y=z['y'];bad=z['z'];m=lab[:,0]-lab[:,1]
        assert records[j^2]['y']==bad and records[j^2]['z']==y and bad!=y
        q.append(dict(id=z['id'],style=z['w'],topic=z['t'],question=z['text'],correct=y,other=bad,margin=m.mean(),chosen=y if m.mean()>0 else bad,order1=m[0],order2=m[1]))
    csvout('answers',q)
    print('same number after change',sum(q[i]['chosen']==q[i^2]['chosen'] for i in range(len(q)) if i%4<2),'of 256')
if __name__=='__main__':
    cases()
    n,f=start();mod=Model()
    webcheck(n,f,mod);geom(n,mod);old(n,f)
    print('audit complete')
