"""S7 fresh transfer. Stem and candidate literals are checked before inference."""
from runner21 import *
from statcommon import writecsv,stats,hit
from tasks import enc,labels,LABELS,T
from format21 import filler
import hashlib
def deck():
    lines=(C/'newdeck.txt').read_text().splitlines()
    old=[v['stem'] for v in readset('questions')]
    classid=-1;rows=[];counts=[]
    prev=set(x.lower() for x in old)
    for line in lines:
        if line.startswith('#'):
            classid+=1;assert line==f'# {classid}';counts.append(0);continue
        sample=line.split('|');assert len(sample)==2
        for w,q in enumerate(sample):
            assert q.lower() not in prev and q[-1] in '.?' and not any(k in q.lower() for k in sum(LABELS,[])),q
            prev.add(q.lower())
            rows.append(dict(fam=16*classid+counts[-1],style=w,stem=q,leaf=classid))
        counts[-1]+=1
    assert counts==[16]*8
    return rows

class V7deck(Tasks):
    def __init__(self,ds,mode):
        self.ex=[];self.r=[];self.req=collections.defaultdict(list);self.labels=[]
        new=ds=='extra'
        records=deck() if new else [v for v in readset('questions') if v['fold']=='fit']
        for r in records:
            y=r['leaf'];common=enc(r['stem'])
            for g in range(3):
                real,foil=labels(y,g)
                options=[enc(' '+real),enc(' '+foil)]
                for order in range(2):
                    a0,b0=(real,foil) if order==0 else (foil,real)
                    line='Possible topics: '+a0+' or '+b0+'.'
                    size=len(enc('\n'+line))
                    tail='\nThis problem is about'
                    which=len(common)+1
                    if mode=='fill':line=filler[size]
                    text=r['stem']+'\n'+line+tail
                    if mode=='front':
                        text=line+'\n'+r['stem']+tail;which=0
                    p=enc(text)
                    assert len(p)==len(common)+size+len(enc(tail))
                    if mode=='front':
                        assert sorted(p)==sorted(enc(r['stem']+'\n'+line+tail))
                    start=which+len(enc('Possible topics:'))
                    lab=[]
                    if mode!='fill':
                        for label in [a0,b0]:
                            tok=enc(' '+label)
                            assert p[start:start+len(tok)]==tok
                            lab+=list(range(start,start+len(tok)))
                            start+=len(tok)+1
                    self.labels.append(lab)
                    ix=len(self.ex)
                    self.ex.append((g,r['fam'],r['style'],order,p,options,which-1 if which else len(enc(line))+1))
                    wr={}
                    for j in sorted(range(2),key=lambda o:-len(options[o])):
                        ans=options[j]
                        h=tuple(p+ans[:-1])
                        if h not in wr:
                            wr[h]=len(self.r);wr[tuple(p)]=len(self.r)
                            self.r.append((h,len(p)-1,self.ex[-1][-1],ix))
                        for pos,tok in enumerate(ans):
                            self.req[wr[h]].append((len(p)-1+pos,tok,ix*2+j))

def file(a,s,ds,m,op):
    return J/f'deck_{key(a,s)}_{ds}_{m}_{op}.npz'
def run_one(n,f,a,s,ds,m,op):
    dest=file(a,s,ds,m,op)
    if dest.exists():return
    task=V7deck(ds,m);out={}
    def record(k,h):
        np.add.at(out.setdefault(k,task.empty()),b.targets,b.score(n,h))
    for i,b in enumerate(task.batches()):
        if op=='gate':
            h=f(n,b.x)
            if not i:err=validate(n,f,a,b,h)
            record('root',h)
            continue
        p=Replay(n,b.x)
        if not i:err=validate(n,f,a,b,p.true)
        record('root',p.true)
        k4,f4=p.mem[4];k5,f5=p.mem[5]
        record('old',p.suffix({6:(k4,f4)}));record('new',p.suffix({6:(k5,f5)}))
        if ds=='extra' and m!='fill':
            mask=np.zeros((len(b.x),p.t),dtype='i')
            for jj,r in enumerate(b.ei):mask[jj,task.labels[r]]=1
            loc=gpu(mask)[:,None,:,None].bool()
            record('hold',p.suffix({6:(torch.where(loc,k4,k5),torch.where(loc,f4,f5))}))
        del p
    v={k:u.reshape(-1,2) for k,u in out.items()}
    assert all(np.isfinite(y).all() and (y<0).all() for y in v.values())
    peak=0.
    if ds=='extra' and op!='gate':
        root=np.load(file(a,s,ds,m,'gate'))
        assert all(np.array_equal(root[k],u) for k,u in task.meta().items())
        peak=abs(v['root']-root['root']).max()
    assert peak<1.e-4
    save(dest,dict(**v,**task.meta(),peak=peak,errors=err))
    print('saved',dest.name,'error',peak,flush=True)

def score(p,ds):
    n=16 if ds=='extra' else 32
    with np.load(p) as z:
        assert float(z['peak'])<1.e-4 and np.max(z['errors'])<1.e-4
        assert (z['g'].reshape(8,n,2,3,2)==np.arange(3)[None,None,None,:,None]).all()
        return {k:(z[k][:,0]-z[k][:,1]).reshape(8,n,2,3,2).mean(-1) for k in z.files if z[k].ndim==2}
def gates():
    rows=[]
    for a,s in [('base',61036),('full',3000),('full',6000)]:
        for m in ['plain','fill','front']:
            dest=file(a,s,'extra',m,'gate')
            if not dest.is_file():continue
            v=score(dest,'extra')['root']
            for g in range(3):
                u=hit(v[...,g])
                for node in [-1,*range(1<<g)]:
                    x=u if node==-1 else u[np.arange(8)//(8>>g)==node]
                    l,r=[stats(x[...,k],len(x)) for k in (0,1)]
                    row=dict(model=a,step=s,mode=m,level=g+1,node=node,first=l['mean'],second=r['mean'],al=l['l95'],bl=r['l95'],
                        passes=min(l['l95'],r['l95'])>.5,**stats(x.mean(-1),len(x)))
                    rows.append(row)
                    if node==-1:print(a,s,m,g+1,'first second gate',round(l['mean'],3),round(r['mean'],3),row['passes'])
    writecsv('extra_gate.csv',rows)
def check():
    print('fresh',sha(C/'newdeck.txt'))
    for ds in ['extra','fit']:
        for m in ['plain','fill','front']:
            t=V7deck(ds,m)
            print(ds,m,len(t.ex),len(t.r),max(map(lambda x:len(x[0]),t.r)))
            if ds=='fit' and m=='plain':
                u=Tasks('questions','plain','fit')
                assert u.ex==t.ex and u.r==t.r and u.req==t.req
    counts=[]
    for a in [deck(),readset('questions')]:
        counts.append([set(enc(x['stem'])) for x in a])
    jmax=max(len(t&u)/len(t|u) for t in counts[0] for u in counts[1])
    print('Maximum BPE unigram Jaccard between fresh and original',jmax,flush=True)
@torch.no_grad()
def run(spec,op):
    init()
    for a,s in points(spec):
        n,f=load(a,s)
        if op=='act':
            assert a=='full' and (G/'extra_gate.csv').exists() and all(file(a,s,'extra',m,'gate').exists() for m in ['plain','fill','front'])
        for m in ['plain','fill','front']:
            run_one(n,f,a,s,'extra',m,op)
            if op=='act' and m!='plain':run_one(n,f,a,s,'fit',m,op)
        del n,f;gc.collect();torch.cuda.empty_cache()
    if op=='gate':gates()
if __name__=='__main__':
    if len(sys.argv)>1:run(*sys.argv[1:])
    else:check()
