"""Counterfactual source, task, and L8 component swaps. Gate from the pre-intervention behavior screen."""
from qualify import *
from analysis16 import rows
from parts import bridge, extra, readmaps, decompose, suffices, histD
from bridge import without
from store import project as project_d
def batch(net,f,m,b,tasks,salt,check):
    x=gpu([t['ids'] for t in tasks]);labels=gpu([t['labels'] for t in tasks]);idx=gpu([[x.size(1)-1]]*len(x))
    p=Matrix(net,f,x,idx,check)
    v,pred,mu,d=decompose(p,m)
    post,features,hs=bridge(p,d,salt=salt)
    part,hs2=extra(p,d,salt,True)
    assert not set(post)&set(part)
    post.update(part)
    post.update(suffices(p,pred,mu))
    post.update(p.swap({'allPred':pred,'allDoc':pred+(v['F7']-pred).mean(2,keepdim=True),
                        'allD16':pred+mu+project_d(d,b['D'],16),'allSimple':__import__('fit').reg(m['simple'],v)}))
    post['ref']=p.h9
    z={k:select(p,h,labels) for k,h in post.items()}
    # Retain all heads and position weights for inspection, plus real L7,8,9 activations
    for t in [7,8,9]:
        z['a_'+str(t)]=p.att[t][:,:,0]
        z['d_'+str(t)]=histD(p.att[t],d)[:,:,0]
        z['r_'+str(t)]={7:p.r7,8:p.r8,9:p.r9true}[t][:,:,0]
        z['q_'+str(t)]=p.q[t][:,:,0]
    z['z8A']=p.h8[:,0]
    z['z8B']=hs['B'][:,0]
    z['z8C']=hs['C'][:,0]
    z['z8D']=hs['D'][:,0]
    z['z8E']=hs['E'][:,0]
    z['a8x']=p.ar[:,0];z['ffn8']=p.moe[:,0]
    return npdict(z)
def run(n,f,case,mode,v):
    gate=[r for r in rows(log/(case+'_gate.csv')) if r['mode']==mode and int(r['v'])==v][0]
    assert gate['level']=='strong' and gate['selective']=='True'
    tasks=load(mode,v);m,b=readmaps(case)
    dest=out/f'{case}_sem_{mode}_{v}.npz'
    if dest.exists():
        print('exists',dest,flush=True)
        return
    t=time.time();entries=[]
    for j in range(0,len(tasks),64):
        ts=tasks[j:j+64]
        assert all(z['g']==ts[i^8]['g'] and z['id']^2==ts[i^2]['id'] for i,z in enumerate(ts))
        entries.append(batch(n,f,m,b,ts,j,j==0))
    z={k:np.concatenate([e[k] for e in entries]) for k in entries[0]}
    prev=np.load(out/f'{case}_native_{mode}_{v}.npz')['answer']
    maxerr=0
    for key in ['ref','A','tok_null','q8own','factOPDT','wr8own','full8','eq8own','d8own','clampA']:
        err=np.abs(z[key][:,:8]-prev[:,:8]).mean()
        maxerr=max(maxerr,err)
        assert err<.001,(key,err)
    for a,c in [('B','factold'),('askold','q8other'),('askOPDT','q8phrase'),('jointother','q8other'),('jointphrase','q8phrase')]:
        err=np.abs(z[a][:,:8]-z[c][:,:8]).mean()
        maxerr=max(maxerr,err)
        assert err<.001,(a,c,err)
    save(dest,z)
    print(case,mode,v,'N',len(tasks),'maxMAE',maxerr,'seconds',round(time.time()-t,2),'peak',peak(),flush=True)
if __name__=='__main__':
    with torch.no_grad():
        for case in sys.argv[1:]:
            n,f=boot(case)
            for v in [0,1]:
                for mode in ['action','direct']:run(n,f,case,mode,v)
            del n,f;torch.cuda.empty_cache()
