"""Pre-answer features. Unpadded pooling. No option labels or answer tokens."""
from runner21 import *
from tasks import enc
import pyarrow.parquet as pq
from model import apply_rope_q
def npy(t):return t.detach().cpu().numpy()
def mat(x):
    # [positions,4,128], pooled fit tokens only, separate per head
    z=x.transpose(1,0,2).astype('d')
    mu=z.mean(1)
    yc=z-mu[:,None]
    w,u=np.linalg.eigh(yc.transpose(0,2,1)@yc)
    r=np.linalg.eigh(z.transpose(0,2,1)@z)[1][...,-8:][...,::-1]
    return np.ascontiguousarray(u[...,-8:][...,::-1]),mu,w[...,::-1].copy(),r.copy()
def xt(a):return a.swapaxes(-1,-2)
def directions(net,fit,pairs):
    basis={}; out={}
    rng=np.random.default_rng(1223)
    for t,z in fit.items():
        u,mu,w,r=mat(z)
        basis[t]=u
        out.update({f'pcs{t}':u,f'raw{t}':r,f'eigs{t}':w,f'mu{t}':mu})
        j=net.body_layer_map[t-1] if t else -1
        wk=net.body_wk[j] if t else net.attn0_wk
        norm=net.kn_b[j] if t else net.kn0
        weight=npy(wk.weight).reshape(4,128,384).astype('d')
        out[f'W{t}']=weight
        out[f'norm{t}']=npy(norm.w)
        u0,w0,_=np.linalg.svd(weight,full_matrices=False)
        out[f'prj{t}']=u0[:,:,:4]
        out[f'rnd{t}']=np.linalg.qr(rng.normal(size=(4,128,4)))[0]
        c=(xt(u)@weight);su=np.linalg.svd(c,full_matrices=False)[0]
        out[f'w8_{t}']=(u@su)[:,:,:4]
        out[f'p4_{t}']=u[:,:,:4]
        out[f'sw{t}']=w0
    for i,j in pairs:
        a,b=basis[i],basis[j]
        u,s,vh=np.linalg.svd(xt(a)@b)
        left=a@u;right=b@xt(vh)
        out[f'cos{i}_{j}']=s
        assert np.allclose(xt(left)@right,s[:,:,None]*np.eye(8))
        for t,r in [(i,left),(j,right)]:
            out[f'hi{t}']=r[:,:,:4];out[f'lo{t}']=r[:,:,4:]
            assert np.allclose(xt(r)@r,np.eye(8))
    return out
def dst(a,s):return J/f'feats_{key(a,s)}.npz'
def maps(a,s):return J/f'maps_{key(a,s)}.npz'
def qdata(n,f,a,s):
    dat=readset('questions')
    fit=np.array([r['fold']=='fit' for r in dat]);stem=[enc(r['stem']) for r in dat]
    starts=time.monotonic()
    out=collections.defaultdict(list);K=collections.defaultdict(list)
    ls=np.array([len(z) for z in stem]);T=2*((max(ls)+1)//2)
    assert all(dat[i]['fam']==dat[i+1]['fam'] and fit[i]==fit[i+1] for i in range(0,len(dat),2))
    refset=[0,*sorted(n.ref_set)]
    for start in range(0,len(dat),128):
        sl=slice(start,start+128)
        x=np.full((128,T),50256,np.int32)
        for j,txt in enumerate(stem[sl]):x[j,:len(txt)]=txt
        x=gpu(x);p=Replay(n,x)
        if start==0:
            err=(p.true-f(n,x)).abs().max().item();assert err<1e-4
        el=gpu(ls[sl]); mask=torch.arange(T,device='cuda')[None,:]<el[:,None]
        train=mask&torch.tensor(fit[sl],device='cuda')[:,None]
        ui=torch.arange(len(x),device='cuda')
        def take(name,v):
            v=v.reshape(128,T,-1)
            out[name].append(npy((v*mask[:,:,None]).sum(1)/el[:,None]))
            out[name+'_end'].append(npy(v[ui,el-1]))
        for t in refset:
            k,fv=p.mem[t]
            for obj,z in [('K',k),('V',p.v[t]),('F',fv)]:
                take(obj+str(t),z.transpose(1,2))
            K[t].append(npy(k.transpose(1,2)[train]))
        for t in range(10):
            take('X'+str(t),p.true if t==9 else p.snap[t+1][0])
        take('embed',p.snap[0][0])
        del p
    vals={k:np.concatenate(v) for k,v in out.items()}
    vals.update(dict(length=ls,fit=fit,leaf=np.array([r['leaf'] for r in dat]),step=s,check=err))
    pairs=[(1,2)]+([(4,5),(7,8)] if a=='full' else [])
    d=directions(n,{t:np.concatenate(v) for t,v in K.items()},pairs)
    save(maps(a,s),d);save(dst(a,s),vals)
    print('features',a,s,refset,'secs',time.monotonic()-starts,'check',err,'GB',torch.cuda.max_memory_allocated()/1.e9,flush=True)
def bags(n,f,a,s):
    raw=pq.read_table(MMLU,columns=['subject','question']).to_pylist()
    for ds in ('m32','m24'):
        z=np.load(S/(ds+'.npz'))
        count=len(z['ids'])//16
        order=np.arange(16*count).reshape(16,-1,2).transpose(1,0,2).ravel().argsort()
        ids=z['ids'][order,:20];rows=z['row'][order]
        subjects=np.array([raw[j]['subject'] for j in rows]).reshape(16,count)
        assert len(set(subjects[:,0]))==16 and np.all(subjects==subjects[:,:1])
        for i,x in zip(rows,ids):
            assert enc(raw[i]['question'])[:20]==x.tolist()
        for tag in ['native','scramble']:
            path=J/f'bag_{key(a,s)}_{ds}_{tag}.npz'
            if path.exists():continue
            rng=np.random.default_rng(1223+count)
            x=ids if tag=='native' else np.stack([rng.permutation(row) for row in ids])
            assert np.array_equal(np.sort(x,axis=1),np.sort(ids,axis=1))
            z=collections.defaultdict(list)
            for beg in range(0,len(x),128):
                b=gpu(x[beg:beg+128]);p=Replay(n,b)
                if not beg:assert (f(n,b)-p.true).abs().max().item()<1.e-4
                for t in [1,2,4,7]:
                    z['K'+str(t)].append(npy(p.mem[t][0]))
                    if t in [1,2]:z['V'+str(t)].append(npy(p.v[t]));z['F'+str(t)].append(npy(p.mem[t][1]))
                del p
            save(path,dict(ids=x,rows=rows,subjects=subjects[:,0],**{k:np.concatenate(v) for k,v in z.items()}))
            print(path.name,flush=True)
@torch.no_grad()
def run(spec):
    init()
    for a,s in points(spec):
        assert path(a,s,'questions').is_file() and path(a,s,'questions',fold='fit').is_file(),(a,s)
        if dst(a,s).is_file() and (a!='base' or s!=61036 or (J/f'bag_{key(a,s)}_m24_scramble.npz').exists()):continue
        n,f=load(a,s)
        if not dst(a,s).exists():qdata(n,f,a,s)
        if a=='base' and s==61036:bags(n,f,a,s)
        del n,f;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run(sys.argv[1])
