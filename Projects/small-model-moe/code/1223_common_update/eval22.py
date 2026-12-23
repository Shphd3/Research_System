from core22 import *
from runner21 import Batch,save
def batches(ds):
    records=[];targets=collections.defaultdict(list)
    for j,z in enumerate(ds):
        for g in ([0,2,3] if z['split']=='new' else [0,2]):
            gold,other=(str(z['y']),str(z['z'])) if g==3 else labels(z['t'],g)
            stem=enc(z['text'])
            for o,(a,b) in enumerate([(gold,other),(other,gold)]):
                cue=(f'\nPossible answers: {a} or {b}.\nThe answer is' if g==3 else f'\nPossible topics: {a} or {b}.\nThis problem is about')
                hx=stem+enc(cue);assert enc(z['text']+cue)==hx
                for k,s in enumerate([gold,other]):
                    ans=enc(' '+s);r=len(records)
                    records.append((hx+ans[:-1],len(hx)-1,len(stem),j))
                    for i,token in enumerate(ans):targets[r].append((len(hx)-1+i,token,((j*4+g)*2+o)*2+k))
    order=np.argsort([len(r[0]) for r in records],kind='stable');i=0
    while i<len(order):
        j=min(i+160,len(order))
        while len(records[order[j-1]][0])*(j-i)>6000:j-=1
        yield Batch(records,targets,order[i:j]);i=j
def native(n,f,split):
    ds=rows(split);a=np.zeros((len(ds),4,2,2),dtype=float)
    for i,b in enumerate(batches(ds)):
        h=f(n,b.x)
        if not i:guard(n,f,Replay(n,b.x),b.end)
        np.add.at(a.reshape(-1),b.targets,b.score(n,h))
    save(W/(split+'_native.npz'),dict(lp=a))
    m=(a[:,:,:,0]-a[:,:,:,1]).mean(-1)
    print(split,(m>0).sum(0),'paired',((m[::4]>0)&(m[2::4]>0)).sum(0),flush=True)
    if split=='hold':
        old=np.load(TOP/'1223_semantic_write/p0_base_061036_questions_plain_hold.npz')['lp'].reshape(512,3,2,2)
        print('vs E21',np.abs(old[:,[0,2]]-a[:,[0,2]]).max(),flush=True)
def boot(x):
    x=np.array(x); w=np.random.default_rng(122322).multinomial(len(x),np.ones(len(x))/len(x),5000)
    return [x.mean(),*np.quantile(w@x/len(x),[.025,.975])]
def gates():
    out=[]
    for split in ['new','hold']:
        a=np.load(W/(split+'_native.npz'))['lp']
        m=(a[:,:,:,0]-a[:,:,:,1]).mean(-1)
        for g in ([0,2,3] if split=='new' else [0,2]):
            ok=(m[:,g]>0).reshape(256,2)
            for style,x in [('a',ok[:,0]),('b',ok[:,1]),('avg',ok.mean(1))]:
                v=x.reshape(-1,2).mean(1) if split=='new' else x
                z=boot(v)
                out.append(dict(split=split,task=g,style=style,correct=int(x.sum()*(2 if style=='avg' else 1)),n=len(x)*(2 if style=='avg' else 1),acc=z[0],lo=z[1],hi=z[2],lo_topic=boot(x.reshape(8,-1).mean(1))[1]))
            if g==3:
                z=ok.reshape(-1,2,2).all(1)
                for j in range(2):
                    v=z[:,j];a=boot(v)
                    out.append(dict(split=split,task=g,style='joint'+str(j),correct=int(v.sum()),n=len(v),acc=a[0],lo=a[1],hi=a[2],lo_topic=boot(v.reshape(8,-1).mean(1))[1]))
    csvout('ability',out)
if __name__=='__main__' and sys.argv[1]=='p0':
    n,f=start()
    for tag in ['new','hold']:native(n,f,tag)
    gates()
class Model:
    def __init__(self):
        self.z=torch.load(W/'fit.pt',weights_only=True)
        self.ms=[mlp().eval() for i in range(4)]
        for i,m in enumerate(self.ms):m.load_state_dict(self.z[str(i)])
    def variants(self,x,d):
        z=self.z;u=z['U'][:,:,:8];v=z['rnd'][:,:,:,:8]
        par=pj(d,u);orth=d-par
        assert (pj(orth,u)).abs().max()<1e-4
        yield 'A',torch.zeros_like(d)
        yield 'B',par
        yield 'C',orth
        for j in [4,16,32]:yield 'B'+str(j),pj(d,z['U'][:,:,:j])
        for j,q in enumerate(v):yield 'R'+str(j),pj(d,q)
        r=pj(d,v[0]);a=par.norm(dim=-1,keepdim=True);b=r.norm(dim=-1,keepdim=True);g=torch.minimum(a,b)
        m=par*(g/a.clamp_min(1e-9));rand=r*(g/b.clamp_min(1e-9))
        assert (m.norm(dim=-1)-rand.norm(dim=-1)).abs().max()<1e-4
        yield 'matchB',m
        yield 'matchR',rand
        inp=(x-z['mu'])/z['sd']
        for label,y in [('linear',inp@z['ridge']+z['bias']),('mlp',torch.stack([m(inp[:,j]) for j,m in enumerate(self.ms)],1))]:
            yield label,par+(y-pj(y,u))
            yield label+'All',y
    def edits(self,p,web):
        x,d=pack(p);k=x[...,:128]
        ff=p.mem[2][1]
        assert torch.equal(p.mem[3][0],p.mem[2][0]) and torch.equal(ff,p.mem[3][1])
        for tag,y in self.variants(x,d):
            yield tag,rot(p,k+y),ff
        if web:
            yield 'F',p.mem[2][0],p.mem[1][1]
            yield 'KF',p.mem[1][0],p.mem[1][1]
def read(p,k,ff):
    return native_sdpa(p.q[3],k,torch.cat([p.v[0],ff],-1),p.m[3])
def runtext(n,f,mod,tag):
    ds=rows(tag);orig=np.load(W/(tag+'_native.npz'))['lp']
    scores=collections.defaultdict(lambda:np.zeros_like(orig))
    for i,b in enumerate(batches(ds)):
        p=Replay(n,b.x)
        if not i:guard(n,f,p,b.end)
        def score(name,h):np.add.at(scores[name].reshape(-1),b.targets,b.score(n,h))
        score('D',p.true)
        for name,k,ff in mod.edits(p,False):
            if tag=='hold' and name not in ['A','B','C','mlp','linear','mlpAll','linearAll','R0']:continue
            score(name,p.suffix({3:(k,ff)}))
        del p
        if i%15==0:print(tag,i,round(time.monotonic()-now,1),flush=True)
    err=np.max(np.abs(orig-scores['D']));print(tag,'vs native',err,flush=True);assert err<1e-4
    save(W/(tag+'_test.npz'),scores)
def webdata(n,f,mod):
    ids=gpu(np.load(W/'pages.npy'));z=collections.defaultdict(list)
    for i,t in enumerate(ids.split(32)):
        p=Replay(n,t[:,:-1]);target=t[:,-32:]
        if i==0:guard(n,f,p,gpu([96]*len(t)))
        def scores(v):
            return -n.head(n.nf(v[:,-32:])).log_softmax(-1).gather(-1,target[...,None]).squeeze(-1)
        def keep(name,val):z[name].append(val.detach().cpu().numpy())
        keep('D',scores(p.true));keep('target',target)
        k,ff=p.mem[2];r=read(p,k,ff)
        for name,kk,f2 in mod.edits(p,True):
            keep(name,scores(p.suffix({3:(kk,f2)})))
            keep('k_'+name,(k-kk).square().sum((1,2,3)))
            keep('r_'+name,(r-read(p,kk,f2))[:,:,-32:].square().sum((1,2,3)))
        if i%4==0:print('web',i,round(time.monotonic()-now,1),flush=True)
        del p
    save(W/'web.npz',{k:np.concatenate(x) for k,x in z.items()})
def external(n,f,mod):
    out=[]
    for tag in ['new','hold']:
        q,meta=extract(n,f,tag);a=q[:,:,:128];dat=a-a.mean(1,keepdim=True)
        for j,b in enumerate([mod.z['U'][:,:,:8],*mod.z['rnd'][:,:,:,:8]]):
            e=(dat@b).square().sum((1,2))/dat.square().sum((1,2))
            for h in range(4):out.append({'dataset':tag,'head':h,'basis':['primary','random0','random1','random2'][j],'energy':e[h].item()})
    csvout('external',out)
if __name__=='__main__' and sys.argv[1]=='main':
    now=time.monotonic();n,f=start();mod=Model()
    for tag in sys.argv[2:]:
        if tag=='external':external(n,f,mod)
        elif tag=='web':webdata(n,f,mod)
        else:runtext(n,f,mod,tag)
    print('seconds',time.monotonic()-now,'peak mem',torch.cuda.max_memory_allocated())
