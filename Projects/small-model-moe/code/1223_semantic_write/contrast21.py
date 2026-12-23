"""P0 stress controls. Exactly balanced assignments and query targets."""
from runner21 import *
from tasks import labels,enc
from statcommon import hit,stats,writecsv
def stories():
    pairnames=['Alice Bob','David Emma','Tom Mary','James Sarah','John Anna','Sam Jane','Peter Lucy','Jack Kate','Robert Lisa','Paul Rose','Adam Grace','Mark Helen','Henry Susan','Ben Julia','Ryan Linda','Frank Jill']
    colors=['red blue','green white','black yellow','orange brown','pink purple','gold silver','gray blue','purple red']
    nums=['17 42','23 65','31 74','12 57','29 52','34 91','27 85','16 73']
    for ix,pair in enumerate(pairnames):
        names=pair.split()
        for j in range(4):
            c=j//2
            tags=(colors if c==0 else nums)[(ix+2*(j%2))%8].split()
            word=['color','code'][c]
            for x,y,o,q in itertools.product(range(2),repeat=4):
                order=(o,o^1)
                label=q^x^y
                name=names[q]
                opts=[enc(' '+tags[label]),enc(' '+tags[label^1])]
                assert all(len(z)==1 for z in opts)
                data=[f'The {word} for {names[k]} is {tags[k^x^y]}.' for k in order]
                bx=['A','B']
                left=' '.join(f'{names[k]} has box {bx[k^x]}.' for k in order)
                right=' '.join(f'The {word} for box {bx[k]} is {tags[k^y]}.' for k in (0,1))
                for t,text in enumerate([
                    f'The {word} for {name} is {tags[label]}. The {word} for {name} is',
                    ' '.join(data)+f' The {word} for {name} is',
                    left+' '+right+f" The {word} for {name}'s box is"]):
                    yield (ix,j,c,x,y,o,q,t),enc(text),opts
def itempairs():
    rows=[r for r in readset('questions') if r['fold']=='hold']
    texts=np.array([r['stem'] for r in rows]).reshape(8,32,2)
    for g in range(3):
        for left in range(8):
            right=left^(4>>g)
            if left>right:continue
            for i,w in itertools.product(range(32),range(2)):
                x,y=texts[left,i,w],texts[right,i,w]
                u,v=labels(left,g)
                for flip,ask,order in itertools.product(range(2),repeat=3):
                    a,b=(x,y) if not flip else (y,x)
                    correct=flip^ask
                    one,two=(u,v) if not order else (v,u)
                    need='AB'[ask]
                    text=f'Problem A: {a}\nProblem B: {b}\nPossible topics: {one} or {two}.\nThe topic of problem {need} is'
                    opts=[enc(' '+u),enc(' '+v)][::1-2*correct]
                    yield (g,left,i,w,flip,ask,order),enc(text),opts
def packset(gen):
    rows=[];request=collections.defaultdict(list);meta=[]
    for itid,(info,pref,opts) in enumerate(gen()):
        meta.append(info)
        first=len(rows)
        for o in sorted(range(2),key=lambda y:-len(opts[y])):
            lab=opts[o];index=len(rows)
            if len(lab)==1 and first!=index:index=first
            else:rows.append((pref+lab[:-1],len(pref)-1,len(pref),itid))
            for j,t in enumerate(lab):request[index].append((len(pref)-1+j,t,itid*2+o))
    return rows,request,np.asarray(meta)
@torch.no_grad()
def run(spec,what):
    init()
    for a,s in points(spec):
        assert path(a,s,'questions').exists()
        n,f=load(a,s)
        for kind,gen in [('stories',stories),('twin',itempairs)]:
            if what!='both' and what!=kind:continue
            dest=J/f'{kind}_{key(a,s)}.npz'
            if dest.exists():continue
            rows,req,meta=packset(gen)
            lp=np.zeros(len(meta)*2,np.float64)
            length=np.array([len(z[0]) for z in rows])
            ix=np.argsort(length,kind='stable')
            start=time.monotonic();i=0
            while i<len(ix):
                j=min(len(ix),i+240)
                while length[ix[j-1]]*(j-i)>6300:j-=1
                b=Batch(rows,req,ix[i:j])
                h=f(n,b.x)
                if not i:err=validate(n,f,a,b,h)
                np.add.at(lp,b.targets,b.score(n,h))
                del h
                i=j
            lp=lp.reshape(-1,2)
            assert np.isfinite(lp).all() and np.all(lp<0)
            save(dest,dict(meta=meta,lp=lp,err=err))
            print('saved',dest.name,'labels',len(lp),'secs',time.monotonic()-start,flush=True)
        del n,f;gc.collect();torch.cuda.empty_cache()
def tables():
    aa=[];bb=[]
    for file in sorted(J.glob('stories_*.npz')):
        _,a,s=file.stem.split('_')
        z=np.load(file)
        m=(z['lp'][:,0]-z['lp'][:,1]).reshape(16,2,2,2,2,2,2,3)
        for c,kind in enumerate(['color','code']):
            for k,task in enumerate(['copy','single','twohop']):
                val=m[:,c,...,k] # 16,2,x,y,o,q
                r=hit(val)
                u=val.min(axis=3)>0
                rev=val.min(axis=2)>0
                who=val.min(axis=-1)>0
                both=val.min(axis=(2,3,5))>0
                aa.append(dict(model=a,step=int(s),kind=kind,task=task,total=val.size,correct=r.sum(),**stats(r.reshape(16,-1).mean(1),1),
                               pairs=u.size,swap_color=u.mean(),swap_owner=rev.mean(),swap_ask=who.mean(),all_conditions=both.mean(),
                               follows=hit(val.mean(3)).mean(),last_named=r[:,:,:,:,0,1].mean(),first_named=r[:,:,:,:,0,0].mean()))
    for file in sorted(J.glob('twin_*.npz')):
        _,a,s=file.stem.split('_')
        z=np.load(file)
        m=(z['lp'][:,0]-z['lp'][:,1]).reshape(3,4,32,2,2,2,2).mean(-1)
        for g in range(3):
            x=m[g];r=hit(x)
            item=r.mean((2,3,4))
            bb.append(dict(model=a,step=int(s),level=g+1,total=x.size,correct=r.sum(),**stats(item,4),
                         askpairs=x.size//2,askboth=int((x.min(-1)>0).sum()),swapboth=int((x.min(-2)>0).sum()),all4=int((x.min((-2,-1))>0).sum()),all4_total=x.size//4,
                         ask_pref=hit(x.mean(-1)).mean(),swap_pref=hit(x.mean(-2)).mean(),both_pref=hit(x.mean((-2,-1))).mean(),
                         first=r[...,0].mean(),second=r[...,1].mean()))
    if aa:writecsv('codes.csv',aa)
    if bb:writecsv('dual.csv',bb)
if __name__=='__main__':
    if len(sys.argv)>1:run(*sys.argv[1:])
    tables()
