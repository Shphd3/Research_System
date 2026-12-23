"""Secondary controls. Keep the trained upstream unchanged, do not inject artificial K."""
from extract21 import *
from geom21 import tr,ov,views,get,writecsv
from model import split_heads

def data_sets():
    data=[r for r in readset('questions') if r['fold']=='hold']
    assert len(data)==512
    ls=np.array([len(enc(r['stem'])) for r in data])
    assert ls.min()>=8
    for i,d in enumerate(data):
        assert d['leaf']==i//64
    x=np.full((len(data),2*((ls.max()+1)//2)),50256,dtype='i')
    for i,d in enumerate(data):x[i,:ls[i]]=enc(d['stem'])
    yield 'self',x,ls
    for panel in ['m32','m24']:
        yield panel,get(panel+'_native')['ids'],None
def capture(n,ref):
    w=np.load(maps('base',61036))['W1']
    u,s,vt=np.linalg.svd(w,full_matrices=False)
    wn=(u@vt)*np.sqrt((s*s).mean(-1))[:,None,None]
    assert np.allclose((wn*wn).sum((1,2)),(w*w).sum((1,2)))
    assert np.array_equal(w.reshape(512,384),npy(n.body_wk[0].weight))
    flat=torch.tensor(wn.reshape(512,384),device='cuda',dtype=torch.float32)
    for panel,x,ls in data_sets():
        out=J/f'geom_input_{panel}.npz'
        if out.exists():continue
        z=collections.defaultdict(list)
        for start in range(0,len(x),128):
            b=gpu(x[start:start+128]);p=Replay(n,b)
            if not start:assert (p.true-ref(n,b)).abs().max().item()<1.e-4
            for l in [1,2]:
                if ls is not None:
                    real=p.mem[l][0]
                    stop=gpu(ls[start:start+128])
                    last=stop[:,None]-8+torch.arange(8,device='cuda')[None,:]
                    z['first_K'+str(l)].append(npy(real[:,:,:8]))
                    z['last_K'+str(l)].append(npy(real.gather(2,last[:,None,:,None].expand(-1,4,-1,128))))
                    continue
                for which,wt in [('trained_',n.body_wk[0].weight),('flat_',flat)]:
                    lin=split_heads(F.linear(p.u[l],wt),4,128)
                    rot=apply_rope_q(n.kn_b[0](lin),p.c,p.s)
                    assert torch.isfinite(rot).all()
                    if which=='trained_':assert torch.equal(rot,p.mem[l][0])
                    z[which+'K'+str(l)].append(npy(rot))
            del p
        arrays={k:np.concatenate(v) for k,v in z.items()}
        if ls is None:
            for l in [1,2]:assert np.array_equal(arrays['trained_K'+str(l)],get(panel+'_native')['K'+str(l)])
        save(out,arrays);print('stored',out.name,flush=True)

def groups(ids):
    for n,kind in [(1,'topic'),(2,'branch'),(4,'subject'),(8,'mixed')]:
        ix=ids.reshape(8//n,n,n,8//n).transpose(0,2,1,3).reshape(8,8)
        assert np.array_equal(np.sort(ix.ravel()),np.sort(ids.ravel()))
        yield kind,ix

def cross():
    rng=np.random.default_rng(1223)
    ids=np.array([rng.permutation(32)+32*i for i in range(8)]).reshape(8,4,8)
    test=dict(np.load(J/'geom_input_self.npz'))
    rows=[];summary=[]
    for site in ('first','last'):
        for style in range(2):
            values={};within={};allvals={}
            for block in range(4):
                for g,ix in groups(ids[:,block]*2+style):
                    zz=views(test,ix,kind=site+'_K')
                    for form in ['raw','center']:
                        v=ov(zz[1][form],zz[2][form])
                        if g=='topic':within.setdefault(form,[]).append(zz[2][form])
                        rows.append(dict(part=site,style=style,block=block,group=g,form=form,overlap=v.mean(),n_family=64))
                        allvals.setdefault((form,g),[]).append(v.mean())
            for form in ('raw','center'):
                ps=np.stack(within[form])
                # For each block use a different block as the partner for K2.
                sim=ov(ps[:,:,None],np.roll(ps,2,axis=0)[:,None,:])
                sim=sim.mean((0,3))
                levels=np.bitwise_xor.outer(np.arange(8),np.arange(8))
                row=dict(part=site,style=style,form=form,families=256,blocks=4)
                for i,g in enumerate(['topic','branch','subject','mixed']):
                    row['cross_layer_'+g]=np.mean(allvals[form,g])
                    row['same_layer_'+g]=sim[(levels>>i==0)&(levels>=(2**(i-1) if i else 0))].mean()
                ch=np.subtract(allvals[form,'topic'],allvals[form,'mixed'])
                row.update(cross_diff=ch.mean(),min_block=ch.min(),max_block=ch.max(),
                  same_diff=row['same_layer_topic']-row['same_layer_mixed'])
                summary.append(row)
    writecsv('geom_hierarchy_blocks.csv',rows);writecsv('geom_hierarchy.csv',summary)
    print('controlled',[(r['part'],r['style'],round(r['cross_diff'],4),round(r['same_diff'],4)) for r in summary if r['form']=='raw'])

def real():
    rows=[]
    for panel,count in [('m32',32),('m24',16)]:
        z=dict(np.load(J/f'geom_input_{panel}.npz'))
        rng=np.random.default_rng(1223)
        ids=np.array([rng.permutation(count)+count*i for i in range(16)]).reshape(16,-1,8)
        for block in range(count//8):
            q=ids[:,block]
            r={}
            for name in ('trained','flat'):
                a=views(z,q,kind=name+'_K')
                for form in ('raw','center'):
                    r[name,form]=ov(a[1][form],a[2][form]).mean(1)
            for form in ('raw','center'):
                for subj,(v,f) in enumerate(zip(r['trained',form],r['flat',form])):
                    rows.append(dict(panel=panel,block=block,group=subj,form=form,trained=v,flat=f,diff=v-f))
    writecsv('geom_projection_bags.csv',rows)
    summ=[]
    for p in ['m32','m24']:
        for form in ['raw','center']:
            tab=[v for v in rows if v['panel']==p and v['form']==form]
            v=np.array([[row[k] for k in ('trained','flat','diff')] for row in tab])
            d=v[:,2].reshape(-1,16).mean(1)
            summ.append(dict(panel=p,form=form,bags=len(v),trained=v[:,0].mean(),flat=v[:,1].mean(),
              diff=d.mean(),min_block=d.min(),max_block=d.max()))
    writecsv('geom_projection.csv',summ)
    print('MMLU',summ,flush=True)
if __name__=='__main__':
    init()
    capture(*load('base',61036))
    cross()
    real()
