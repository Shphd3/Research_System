"""S4. Read trained prompt changes transferred from length-matched, disjoint questions.

At the L6 reader, the input to all components is fixed until its single attention
read. Stem and answer-prefix memory come from L5. Only prompt memory changes.
"""
from runner21 import *
from statcommon import margin,hit,bootw,writecsv,stats
from decompose21 import bdetail

def identity(ex):
    g,fam,w,ordr,prefix,opts,stem=ex
    leaf=fam//64
    cat=leaf>>(2-g)
    # Condition on the exact ordered prompt and absolute location, not its answer.
    return (g,cat//2,stem,tuple(prefix[stem:])),cat%2

def priors(n,f,s,mode):
    task=Tasks('questions',mode,'fit')
    IDs={int(x) for x in task.meta()['fam']}
    d=collections.defaultdict(list)
    count=0
    marked=set()
    for i,b in enumerate(task.batches()):
        p=Replay(n,b.x)
        if not i:assert (p.true-f(n,b.x)).abs().max().item()<1.e-4
        dv=torch.stack([u-v for u,v in zip(p.mem[5],p.mem[4])],1).cpu().numpy()
        for ix,j in enumerate(b.ei):
            if j in marked:continue
            ex=task.ex[j];key,side=identity(ex);a=key[2];b0=a+len(key[3])
            assert tuple(task.r[b.idx[ix]][0][a:b0])==key[3]
            d[key].append((side,dv[ix,:,:,a:b0].copy(),ex[1],ex[2]))
            count+=1;marked.add(j)
        del p
    assert count==len(task.ex)
    # The random allocation is held fixed across the two option orders.
    out={}
    for key,arr in sorted(d.items()):
        ordered=sorted(arr,key=lambda x:(x[2],x[3]))
        grp,vv,src,styles=zip(*ordered)
        x=np.asarray(vv)
        group=np.array(grp)
        r=np.random.default_rng(122300+key[0]*10000+key[1]*500+key[2])
        if group.min()==group.max():continue
        shuffled=r.permutation(group)
        z=np.stack([x[u==j].mean(0,dtype='d') for u in [group,shuffled] for j in [0,1]]).astype('f')
        out[key]=(z,min(int((group==j).sum()) for j in (0,1)))
    print('priors',s,mode,len(out),'groups',count,'items',flush=True)
    return out,IDs

def run_eval(n,f,s,mode):
    dest=J/f'ctxt_{s}_{mode}.npz'
    if dest.exists():return
    av,train=priors(n,f,s,mode)
    task=Tasks('questions',mode,'hold')
    assert not set(task.meta()['fam']).intersection(train)
    valid=np.zeros(len(task.ex),dtype='i')
    data={};dist={};origin=J/f'slice_{s}_questions_{mode}_hold.npz'
    labels=np.array([identity(v)[1] for v in task.ex])
    for i,b in enumerate(task.batches()):
        p=Replay(n,b.x)
        if not i:validate(n,f,'full',b,p.true)
        def add(k,h):
            y=data.setdefault(k,task.empty())
            np.add.at(y,b.targets,b.score(n,h))
        add('ref',p.true)
        k,fv=p.mem[5];k4,f4=p.mem[4]
        # Candidate answers do not contribute to the learned changes.
        T=p.t;pos=torch.arange(T,device='cuda')[None,:]
        m=((pos>=b.stem[:,None])&(pos<=b.end[:,None]))[:,None,:,None]
        masks=m.expand(-1,4,-1,128)
        buf=np.zeros((len(b.x),4,2,4,T,128),'f')
        for ix,j in enumerate(b.ei):
            key,side=identity(task.ex[j])
            if key not in av:continue
            v,number=av[key];a=key[2];b0=a+len(key[3])
            assert tuple(task.r[b.idx[ix]][0][a:b0])==key[3]
            valid[j]=number
            buf[ix,:,:,:,a:b0]=v
        # All label-blind variants are evaluated for each item, regardless of the gold answer.
        cand=torch.from_numpy(buf).to('cuda').transpose(0,1)
        center=cand[:2].mean(0)
        keyroot=torch.where(m,k4,k);froot=torch.where(m,f4,fv)
        def edit(name,a,bb):
            if not i:
                assert torch.equal(a[~masks],k[~masks]) and torch.equal(bb[~masks],fv[~masks])
            add(name,p.suffix({6:(a,bb)}))
        edit('native',k,fv);edit('stale',keyroot,froot)
        edit('mean',keyroot+center[:,0],froot+center[:,1])
        for d in range(4):
            kk=keyroot+cand[d,:,0]
            ff=froot+cand[d,:,1]
            edit('x'+str(d),kk,ff)
            if d<2:
                edit('k'+str(d),kk,froot+center[:,1])
                edit('f'+str(d),keyroot+center[:,0],ff)
        if i%10==0:print('batch',s,mode,i,flush=True)
        del p,cand,buf
    d={k:v.reshape(-1,2) for k,v in data.items()}
    with np.load(origin) as src:
        errs=[abs(d['ref']-src['ref']).max(),abs(d['native']-src['m63']).max()]
        if mode=='plain':errs.append(abs(d['stale']-src['m51']).max())
    assert max(errs)<1.e-4
    assert all(np.isfinite(y).all() for y in d.values())
    print('S4',s,mode,'err',errs,'support',valid.astype(bool).mean(),flush=True)
    save(dest,dict(**task.meta(),**d,valid=valid,side=labels,err=np.array(errs)))

def analysis(s,mode,vals,auc):
    with np.load(J/f'ctxt_{s}_{mode}.npz') as z:
        ok=z['valid'].reshape(8,32,2,3,-1)
        assert np.all(ok==ok[...,:1])
        ok=ok[...,0]
        out={k:margin(z,k) for k in ['native','stale','mean']}
        for group,wrs in [('x',0),('x_null',2),('k',0),('f',0)]:
            for side in [0,1]:
                hitname=group+('_same' if not side else '_other')
                a0,a1=[z[group[0]+str(t+wrs)] for t in (0,1)]
                a=out[hitname]=margin({'lp':np.where(z['side'][:,None]==side,a0,a1)})
    contrasts=[('native','stale'),('mean','stale'),('native','mean'),('x_same','x_other'),('x_null_same','x_null_other'),
      ('k_same','k_other'),('f_same','f_other'),('x_same','mean'),('x_other','mean')]
    # Same indices pair all outputs/conditions. Testing conditional on fit sources.
    w=bootw().reshape(-1,8,32)
    w=np.concatenate([np.ones((1,8,32)),w*256],0)
    for g in [0,1,2]:
        for min_num in (1,2):
            valid=(ok[...,g]>=min_num).astype(float)
            denom=(w*valid.mean(-1)).sum(-1)
            assert denom.min()>0
            info=dict(step=s,mode=mode,level=g+1,min_fit=min_num,families=int(valid.any(-1).sum()),
              trials=int(valid.sum()),min_valid_each=int(valid.sum((1,2)).min()))
            def mean(y):
                return (((w*(y*valid).mean(-1)).sum(-1))/denom).mean(-1)
            for qty,method in [('margin',lambda a:a),('accuracy',hit)]:
                means={k:mean(method(y[...,g])) for k,y in out.items()}
                for one,two in contrasts+[('class','shuffled')]:
                    if one=='class':
                        a,b=means['x_same']-means['x_other'],means['x_null_same']-means['x_null_other']
                    else:a,b=means[one],means[two]
                    vals.append(dict(**info,qty=qty,one=one,two=two,first=a[0],second=b[0],**bdetail(a-b)))
            # compare two rankings without pooling across questions with different label pairs
            avg={}
            for k in ['native','stale','mean','x_same','x_other']:
                m=out[k][...,g];num=8>>g;aa=[]
                for node in range(1<<g):
                    lens=slice(node*num,(node+1)*num)
                    for style in [0,1]:
                        zl,zr=np.split(m[lens,:,style].ravel(),2)
                        mask=valid[lens,:,style].ravel()
                        wa,wb=np.split(w[:,lens].reshape(len(w),-1)*mask,2,axis=1)
                        x=hit(zl[:,None]+zr[None,:])
                        aa.append(((wa@x)*wb).sum(1)/(wa.sum(1)*wb.sum(1)))
                avg[k]=np.mean(aa,0)
            for one,two in contrasts[:4]:
                a,b=avg[one],avg[two]
                auc.append(dict(**info,one=one,two=two,first=a[0],second=b[0],**bdetail(a-b)))
def tables():
    vals=[];auc=[]
    for s in (3000,6000):
        for m in ('plain','nocue'):
            if (J/f'ctxt_{s}_{m}.npz').exists():analysis(s,m,vals,auc)
    writecsv('context.csv',vals);writecsv('context_auc.csv',auc)
    for r in vals:
        if r['level']==3 and r['min_fit']==1 and r['qty']=='margin':
            print(r['step'],r['mode'],r['one'],r['two'],*[round(r[x],4) for x in ['mean','l95','h95']])
@torch.no_grad()
def run(s):
    init()
    n,f=load('full',s)
    for m in ('plain','nocue'):run_eval(n,f,s,m)
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]))
    tables()
