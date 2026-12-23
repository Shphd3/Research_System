"""Follow-up to Experiment 4. No retraining. Exact allocations on six cache components."""
from runner21 import *
from statcommon import p0path
def where(s,name='questions',mode='plain',fold='hold'):
    return J/f'slice_{s}_{name}_{mode}_{fold}.npz'
def edits(p,b,fullset):
    k4,f4=p.mem[4];k5,f5=p.mem[5]
    if fullset:
        pos=torch.arange(p.t,device='cuda')[None,:]
        stem=pos<b.stem[:,None]
        answer=pos>b.end[:,None]
        question=~(stem|answer)
        reg=[x[:,None,:,None] for x in (stem,question,answer)]
        # bits low to high: K(stem), F(stem), K(question), F(question), K(answer prefix), F(answer prefix)
        for code in range(64):
            if code==0:yield 'm0',k4,f4;continue
            if code==63:yield 'm63',k5,f5;continue
            k=k4;f=f4
            for i,m in enumerate(reg):
                if code&(1<<(i*2)):k=torch.where(m,k5,k)
                if code&(2<<(i*2)):f=torch.where(m,f5,f)
            yield 'm'+str(code),k,f
    else:
        yield 'm0',k4,f4;yield 'm63',k5,f5
        yield 'K4F5',k4,f5;yield 'K5F4',k5,f4
        stem=(torch.arange(p.t,device='cuda')[None,:]<b.stem[:,None])[:,None,:,None]
        yield 'm3',torch.where(stem,k5,k4),torch.where(stem,f5,f4)
        yield 'm60',torch.where(stem,k4,k5),torch.where(stem,f4,f5)
def one(n,f,s,name,mode,fold):
    dest=where(s,name,mode,fold)
    if dest.is_file():print('exists',dest.name);return
    task=Tasks(name,mode,fold); data={}
    ref=np.load(p0path('full',s,name,mode,fold))
    for k,z in task.meta().items():assert np.array_equal(z,ref[k])
    start=time.monotonic()
    fullset=(name,mode,fold)==('questions','plain','hold')
    print('start',dest.name,'full',fullset,flush=True)
    for i,b in enumerate(task.batches()):
        p=Replay(n,b.x)
        if not i:assert (p.true-f(n,b.x)).abs().max().item()<1.e-4
        def add(field,z):
            if field not in data:data[field]=task.empty()
            np.add.at(data[field],b.targets,b.score(n,z))
        add('ref',p.true)
        for t,k,v in edits(p,b,fullset):
            add(t,p.suffix({6:(k,v)}))
        if i%6==0:print(dest.name,i,'secs',round(time.monotonic()-start,2),flush=True)
        del p
    out={k:v.reshape(-1,2) for k,v in data.items()}
    err=np.max(abs(out['ref']-ref['lp']))
    if fullset:
        z=np.load(J/f'h3_full_{s:06}_6_questions_plain.npz')
        for k,y in [('m0','KF4'),('m63','KF5'),('m21','K5F4'),('m42','K4F5')]:
            err=max(err,np.max(abs(z[y]-out[k])))
    assert err<1.e-4,err
    save(dest,dict(**task.meta(),**out,check=err))
    print('saved',dest.name,'secs',round(time.monotonic()-start,2),'error',err,'GB',torch.cuda.max_memory_allocated()/1.e9,flush=True)
@torch.no_grad()
def main(s,tag='all'):
    init();s=int(s)
    n,f=load('full',s)
    for d,m,fold in [('questions','plain','hold'),('questions','plain','fit'),('real','plain','hold'),('questions','nocue','hold'),('questions','code','hold'),('questions','shuffle','hold')]:
        if tag=='main' and m!='plain':continue
        one(n,f,s,d,m,fold)
if __name__=='__main__':main(*sys.argv[1:])
