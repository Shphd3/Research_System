from pathlib import Path
import math,os,inspect,time,json,hashlib
import numpy as np
from run19 import Panel,boot,torch,gpu,native_sdpa,rep
O=Path(os.environ['KOUT'])
S=Path(os.environ['SW_OUT'])
WR=[0,1,2,4,7]
READ=[0,1,2,2,4,4,4,7,7,7]
def npy(x):return x.detach().float().cpu().numpy()
def data(tag):return np.load(S/(tag+'.npz'))['ids'].astype('int64')
def net():
    assert torch.cuda.device_count()==1
    free,total=torch.cuda.mem_get_info()
    print('cuda',torch.cuda.get_device_name(),free,total,flush=True)
    assert free>total*.75
    n,f=boot('base-61036')
    torch.cuda.set_per_process_memory_fraction(min(.45,18*1024**3/total))
    assert n.ref_set=={1,2,4,7} and n.body_layer_map==[0,0,0,1,1,1,2,2,2]
    return n,f
def validate(n,f,p):
    f.__globals__['last']=torch.full((len(p.x),),p.x.size(1)-1,device=p.x.device,dtype=torch.long)
    h=f(n,p.x)[7];err=(h-p.true).abs().max().item()
    print('forward max err',err,flush=True);assert err < 1e-4
    for t,a in enumerate(READ):
        assert torch.equal(p.mem[t][0],p.write[a][0]) and torch.equal(p.mem[t][1],p.write[a][2])
def mat(x,center=True):
    # SVD of pooled data, one independent fit per KV head
    z=x.transpose(1,0,2,3).reshape(4,-1,128).astype('float64')
    mu=z.mean(1)
    if center:z=z-mu[:,None]
    b=np.linalg.eigh(z.swapaxes(-1,-2)@z)[1][:,:,-8:][:,:,::-1]
    return b.copy(),mu
@torch.no_grad()
def run():
    n,f=net()
    for tag in ['pilot','m32','m24']:
        seq=data(tag)
        store={}; start=time.monotonic()
        for i in range(0,len(seq),16):
            ids=seq[i:i+16];ids=ids[:,:-1] if tag=='pilot' else ids[:,:20]
            p=Panel(n,gpu(ids))
            if i==0:validate(n,f,p)
            for t in WR:
                for name,x in zip('KV',p.write[t][:2]):
                    store.setdefault(name+str(t),[]).append(npy(x))
        if tag=='pilot':continue
        values={k:np.concatenate(v) for k,v in store.items()}
        # Recover subject-major order exactly
        ix=np.arange(len(seq)).reshape(16,-1,2).transpose(1,0,2).ravel()
        assert len(set(np.load(S/(tag+'.npz'))['row']))==len(seq)
        verify=np.load(S/(tag+'_proj0.npz'))
        for k in ['K1','K2','K4','K7','V1','V2','V4','V7']:
            arr=verify['basis_'+k][:,:,:20]
            err=float(np.abs(arr-values[k][:len(arr)]).max())
            print('reference',tag,k,err,flush=True)
            assert err<.002
        for name,x in values.items():
            np.save(O/f'{tag}_{name}.npy',x[ix.argsort()])
        print('captured',tag,len(seq),time.monotonic()-start,flush=True)
    fit={}
    for layer in WR:
        fit[layer]=mat(np.load(O/f'm32_K{layer}.npy'),False)[0]
    save={}
    for old,cur in zip(WR,WR[1:]):
        cross=fit[old].swapaxes(1,2)@fit[cur]
        _,s,vh=np.linalg.svd(cross)
        rotated=fit[cur]@vh.swapaxes(1,2)
        assert np.allclose(rotated.swapaxes(1,2)@rotated,np.eye(8))
        save[f's{cur}']=s
        save[f'hi{cur}']=rotated[:,:,:4]
        save[f'lo{cur}']=rotated[:,:,4:]
    rng=np.random.default_rng(122303)
    for t in WR:
        pca,mu=mat(np.load(O/f'm24_K{t}.npy'))
        save[f'pc{t}']=pca;save[f'mu{t}']=mu
        save[f'rnd{t}']=np.linalg.qr(rng.normal(size=(4,128,4)))[0]
    np.savez(O/'maps.npz',**save)
    print('peak',torch.cuda.max_memory_allocated())
if __name__=='__main__':run()
