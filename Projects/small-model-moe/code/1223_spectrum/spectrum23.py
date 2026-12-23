"""H23. Centered full spectra and matched per-position tests, in native pre-RoPE coordinates."""
from core22 import *
from depth22 import raw
from sources import readset
from format21 import Variant
from tasks import LABELS
import hashlib, re
Z=Path(os.environ['ZW']); L=Path(os.environ['ZE'])
STAGES=(1,4,7); GROUPS=('LL','LS','SL','SS','rnd')
def output(name,rs):
    with (L/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rs[0]));w.writeheader();w.writerows(rs)
def pages():return np.load(W/'pages.npy')
def inventory():
    A=rows('base')
    Q=[r for r in readset('questions') if r['fold']=='hold']
    assert len(A)==1024 and len(Q)==512
    for r0,id0,t0,w0 in ((A,'id','t','w'),(Q,'fam','leaf','style')):
        assert len(set(x[id0] for x in r0))==len(r0)//2
        assert all(x[id0]==y[id0] and x[t0]==y[t0]==x[id0]//64 and (x[w0],y[w0])==(0,1) for x,y in zip(r0[::2],r0[1::2]))
        assert set(collections.Counter(x[t0] for x in r0).values())=={len(r0)//8}
    fit=[enc(x['text']) for x in A]; test=[enc(x['stem']) for x in Q]
    assert len(set(map(tuple,fit+test)))==1536
    web=pages()
    assert web.shape==(512,129)
    hashes=[hashlib.sha256(np.asarray(x[:128],dtype='<i4').tobytes()).hexdigest() for x in web]
    assert len(set(hashes))==512 and hashes==[x['prefix'] for x in csv.DictReader(open(E/'pages.csv'))]
    print('web 512*129, unique 128 prefixes',len(set(hashes)),'fit/test tokens',sum(map(len,fit)),sum(map(len,test)))
    print('unique prefixes at 20',len(set(tuple(x[:20]) for x in web)))
    match=[]
    for mode in ['plain','fill']:
        task=Variant(mode); req=collections.defaultdict(list)
        for i,rr in task.req.items():
            x,end,length,j=task.r[i];pref=task.ex[j][4]
            for pos,token,target in rr:
                assert j==target//2
                opt=task.ex[j][5][target%2]
                assert list(x[:pos+1])==pref+opt[:pos-end] and token==opt[pos-end]
                req[target].append(pos-end)
        for j,(g,h,w,o,x,opts,length) in enumerate(task.ex):
            q=Q[j//6]
            assert (h,w,g,o)==(q['fam'],q['style'],j%6//2,j%2)
            assert x[:length]==test[j//6]
            ix=q['leaf']//(4,2,1)[g]
            assert opts==[enc(' '+LABELS[g][k]) for k in (ix,ix^1)]
            for k in (0,1):assert sorted(req[j*2+k])==list(range(len(opts[k])))
            if o:
                assert (x==task.ex[j-1][4])==(mode=='fill')
            if not o and mode=='plain':
                match.append(dict(family=h,style=w,level=g,topic=q['leaf'],correct=LABELS[g][ix],other=LABELS[g][ix^1],stem=q['stem']))
        print(mode,len(task.ex),len(task.r),len(req),'fully paired')
    output('pairs',match)
    return fit,test,[list(x[:128]) for x in web]
def extractK(n,f,data):
    ans=collections.defaultdict(list)
    for i in range(0,len(data),64):
        texts=data[i:i+64];sz=max(map(len,texts));sz+=sz%2
        lens=gpu(list(map(len,texts)))
        tokens=gpu([list(v)+[50256]*(sz-len(v)) for v in texts])
        p=Replay(n,tokens)
        if not i:guard(n,f,p,lens//2)
        valid=torch.arange(sz,device='cuda')[None,:]<lens[:,None]
        for a in (1,2,4,5,7,8):
            y=raw(p,a);assert (rot(p,y)-p.mem[a][0]).abs().max()<1e-4
            ans[a].append(y.transpose(1,2)[valid].cpu().numpy())
        del p
    return {a:np.concatenate(v).transpose(1,0,2) for a,v in ans.items()}
def desc(s,a,h,x,y,rng):
    x=x.astype(float);y=y.astype(float)
    mx=x.mean(0);my=y.mean(0);x-=mx;y-=my
    l,U=np.linalg.eigh(x.T@x/len(x));w,V=np.linalg.eigh(y.T@y/len(y))
    l=l[::-1];w=w[::-1];U=U[:,::-1];V=V[:,::-1]
    M=(U.T@V)**2;z=(y@U).var(0)
    assert np.max(abs(M.sum(0)-1))<1e-9 and np.max(abs(M.sum(1)-1))<1e-9
    assert np.max(abs(M@w-z))<1e-8
    newrank=np.argsort(np.argsort(-z));r=np.arange(128)
    rho=l@M@w/(np.linalg.norm(l)*np.linalg.norm(w))
    chance=l.sum()*w.sum()/(128*np.linalg.norm(l)*np.linalg.norm(w))
    geo=[]
    for k in [4,8,16,32,64]:
        group=(r>=k).astype(int)*2+(newrank>=k)
        geo.append(dict(step=s,stage=a,head=h,k=k,overlap=M[:k,:k].sum()/k,expected=k/128,
             energy1=l[:k].sum()/l.sum(),energy2=w[:k].sum()/w.sum(),cos=rho,random=chance,
             cross=int((group==2).sum()),upmass=z[group==2].sum()/z.sum(),full=M.sum()/128))
        if k==32:g=group.copy()
    rnd=np.linalg.qr(rng.normal(size=(128,128)))[0]
    P=np.stack([U[:,g==i]@U[:,g==i].T for i in range(4)]+[rnd[:,:(g==2).sum()]@rnd[:,:(g==2).sum()].T])
    assert np.max(abs(P[:4].sum(0)-np.eye(128)))<1e-8
    return dict(U=U,V=V,M=M,mx=mx,my=my,lam=l,late=w,varlate=z,ranks=newrank,group=g,proj=P),geo
def testaxes(s,a,h,b,x,y,ids,web):
    U=b['U'];x=x@U;y=y@U;x-=x.mean(0);y-=y.mean(0)
    sd=x.std(0);sd2=y.std(0)
    sx=x/sd;sy=y/sd2
    r=(sx*sy).mean(0);rr=(sx*sy[ids]).mean(0)
    cross=(sx*np.roll(sy,128,0)).mean(0) if web else [None]*len(r)
    sl=r*sd2/sd
    return [dict(step=s,stage=a,head=h,domain='web' if web else 'q',rank=j+1,newrank=b['ranks'][j]+1,
        group=GROUPS[b['group'][j]],var1=sd[j]**2,var2=sd2[j]**2,ratio=(sd2[j]/sd[j])**2,
        slope=sl[j],corr=r[j],shift=rr[j],other=cross[j],gain=int(sl[j]>1 and r[j]>rr[j])) for j in range(128)]
def run(s,panels):
    setup(122323);n,f=load('full',s);Fit,Q,Web=panels
    rng=np.random.default_rng(122323);out=[];axes=[];buf={}
    xs=extractK(n,f,Fit)
    for a in STAGES:
        for h in range(4):
            b,geo=desc(s,a,h,xs[a][h],xs[a+1][h],rng)
            for key,value in b.items():buf[f'{a}_{h}_{key}']=value
            out+=geo
    del xs
    check=list(csv.DictReader((E/f'spectra{s}.csv').open()))
    errs=[abs(float(r['overlap'])-z['overlap']) for r in check for z in out if int(r['k'])==z['k'] and int(r['stage'])==z['stage'] and int(r['head'])==z['head']]
    print(s,'prior match',len(errs),max(errs),'counts',[z['cross'] for z in out if z['k']==32])
    assert len(errs)==48 and max(errs)<1e-4
    for web,panel in enumerate([Q,Web]):
        xv=extractK(n,f,panel)
        lens=list(map(len,panel));ids=np.arange(sum(lens))
        for i,j in zip(np.cumsum([0]+lens),lens):ids[i:i+j]=np.roll(ids[i:i+j],37 if web else 1)
        for a in STAGES:
            for h in range(4):
                b={key.split('_')[-1]:v for key,v in buf.items() if key.startswith(f'{a}_{h}_')}
                axes+=testaxes(s,a,h,b,xv[a][h],xv[a+1][h],ids,web)
        del xv
    output(f'geometry{s}',out);output(f'axes{s}',axes)
    np.savez(Z/f'full{s}.npz',**buf)
    print('complete',s,flush=True)
if __name__=='__main__':
    data=inventory();init()
    for s in (6000,3000):run(s,data)
