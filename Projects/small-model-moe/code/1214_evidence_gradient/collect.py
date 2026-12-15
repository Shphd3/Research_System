"""Run the paired panel. Preserve exact per-block inner products, never change weights."""
import argparse, time, sys, json, os, gc
from contextlib import ExitStack
import numpy as np
import torch
import torch.nn.functional as F
from panel import SRC, OLD, OUT, HERE, CONFIG, records, dump, sha
sys.path.insert(0,str(SRC))
from runtime import FrozenLM,make_batch,gradient_rows
from qualify import qualify

PAD=151643
def note(*args):print(time.strftime('%FT%T',time.gmtime()),*args,flush=True)
def parts(xs,n):
    for i in range(0,len(xs),n):yield xs[i:i+n]

def capture(model,layers,rows):
    seen={}
    # Frozen inputs share the same activation across three projections in a layer.
    with ExitStack() as stack:
        for k in layers:
            for b,module in enumerate(model.projections(k)):
                def hook(module,inputs,out,key=(k,b)):
                    out.requires_grad_(True)
                    seen[key]=(inputs[0].detach(),out)
                stack.callback(module.register_forward_hook(hook).remove)
        scores=model.logits(make_batch(rows,PAD))
        labels=torch.tensor([r['target_id'] for r in rows],device='cuda')
        loss=F.cross_entropy(scores,labels,reduction='sum')
        keys=[(k,b) for k in layers for b in range(3)]
        grads=dict(zip(keys,torch.autograd.grad(loss,[seen[key][1] for key in keys])))
        factors={}
        for k in layers:
            hidden=seen[k,0][0]
            assert all(seen[k,b][0].data_ptr()==hidden.data_ptr() for b in (1,2))
            factors[k]=(hidden.cpu(),*[grads[k,b].detach().cpu() for b in range(3)])
        return scores.detach(),factors

def score(rows,logits):
    lp=logits.log_softmax(-1); idmax=lp.argmax(1).cpu().tolist()
    out=lp.gather(1,torch.tensor([[r['target_id'],r['distractor_id']] for r in rows],device='cuda')).cpu().tolist()
    for r,(plus,minus),pred in zip(rows,out,idmax):
        r.update(nll=-plus,other_nll=-minus,gap=plus-minus,top=pred)
        assert np.isfinite(plus) and np.isfinite(minus)

def gram(factors,n,checks,ref,dest):
    # Keep the batch order and compute the same dY^T X as the native E01 implementation.
    # Use slabs of output channels to fit an 8B checkpoint plus the Gram work area on MIG.
    sizes=[arr.shape[2] for arr in factors[0]]
    start=0; obs={}; total=None
    g0=np.load(ref/'gradient_gram.npz')
    nold=len(g0['gram'])
    for b,name in enumerate('QKV',1):
        t0=time.time()
        step=262144//sizes[0]; chunk=step*2
        G=torch.zeros((n,n),dtype=torch.float64,device='cuda')
        buf=torch.empty((n,chunk*sizes[0]),dtype=torch.float32,device='cuda')
        for lo in range(0,sizes[b],chunk):
            hi=min(lo+chunk,sizes[b]);width=(hi-lo)*sizes[0]
            j=0
            for z in factors:
                m=len(z[0])
                prod=torch.bmm(z[b][:,:,lo:hi].transpose(1,2).float(),z[0].float())
                buf[j:j+m,:width].copy_(prod.flatten(1))
                j+=m
            assert j==n
            for off in range(0,width,262144):
                sub=buf[:,off:min(width,off+262144)].contiguous()
                G+=(sub@sub.T).double()
        a=G.cpu().numpy()
        assert np.isfinite(a).all() and (a.diagonal()>=0).all()
        obs[name]=a
        total=a.copy() if total is None else total+a
        note(dest.name,name,'Gram',a.shape,'seconds',round(time.time()-t0,1))
        del buf,sub,prod,G
    checks['dims']={k:v*sizes[0] for k,v in zip('QKV',sizes[1:])}
    checks['old_count']=nold
    checks['gram_relative_error']=float(np.linalg.norm(total[:nold,:nold]-g0['gram'])/np.linalg.norm(g0['gram']))
    np.savez_compressed(dest/'grams.npz',**obs)
    dump(dest/'checks.json',checks)
    note(dest.name,'relative Gram difference',checks['gram_relative_error'])

def run(which,folder):
    torch.manual_seed(1214);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time()
    rows,tests,meta=records(which)
    spec=CONFIG['checkpoints'][which];layers=spec['layers']
    folder.mkdir(exist_ok=False,parents=True)
    meta.update(spec=spec,torch=str(torch.__version__),device=torch.cuda.get_device_name(),seed=1214,
                code={str(f):sha(f) for f in [HERE/'panel.py',HERE/'collect.py',HERE/'env.sh',
                  SRC/'runtime.py',SRC/'qualify.py',SRC/'config.json',SRC.parent/'1210_frozen_context_kv/native.py']})
    dump(folder/'setup.json',meta)
    note(which,'start',meta['gradient_cells'])
    model=FrozenLM(CONFIG,spec)
    checks={}; store={k:[] for k in layers}
    for k in layers:
        layerdir=folder/f'L{k}';layerdir.mkdir()
        old=OLD/'models'/which/f'L{k}'
        g0=np.load(old/'gradient_gram.npz')
        for key in ['fact','stratum','split','group','order']:
            assert [z[key] for z in rows[:len(g0['gram'])]]==g0[key].tolist(),key
        pair=[z for z in rows if z['kind']=='qa' and z['fact']=='4037342']
        checks[k]=qualify(model,k,pair,PAD)
        dump(layerdir/'qualification.json',checks[k])
        note(which,k,'qualified',checks[k]['pass'],checks[k]['grad_vs_autograd_relative_error_q_k_v'])
        if not checks[k]['pass']:raise ValueError('qualification')
    for j,part in enumerate(parts(rows,8)):
        logits,f=capture(model,layers,part)
        score(part,logits)
        for k in layers:
            store[k].append(f[k])
            if j==0:
                g,l,_=gradient_rows(model,k,make_batch(part,PAD))
                repro=torch.cat([torch.bmm(d.float().cuda().transpose(1,2),f[k][0].float().cuda()).flatten(1).cpu() for d in f[k][1:]],1)
                err=float((g-repro).norm()/g.norm())
                checks[k]['factor_relative_error']=err
                assert err<=.0001
                del repro,g
        if j%25==0:note(which,'gradient batch',j)
    with (folder/'rows.jsonl').open('x') as file:
        for r in rows:print(json.dumps(r,ensure_ascii=False),file=file)
    note(which,'collected',len(rows))
    for k in layers:
        data=store.pop(k)
        ref=OLD/'models'/which/f'L{k}'
        old_nll=np.load(ref/'gradient_gram.npz')['fitted_nll']
        checks[k]['max_nll_difference']=float(np.max(np.abs(old_nll-[z['nll'] for z in rows[:len(old_nll)]])))
        device_factors=[tuple(x.cuda() for x in z) for z in data]
        gram(device_factors,len(rows),checks[k],ref,folder/f'L{k}')
        del device_factors,data
        gc.collect();torch.cuda.empty_cache()
    # Sort remaining forward-only rows by length. Keep all key fields for exact pairing.
    tests.sort(key=lambda r:len(r['ids']))
    with torch.no_grad():
        for j,part in enumerate(parts(tests,16)):
            score(part,model.logits(make_batch(part,PAD)))
            if j%50==0:note(which,'forward batch',j)
    with (folder/'probes.jsonl').open('x') as file:
        for r in tests:print(json.dumps(r,ensure_ascii=False),file=file)
    receipt=dict(elapsed_s=time.time()-start,peak_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),n_grad=len(rows),n_forward=len(tests),pid=os.getpid(),
                 hashes={str(f.relative_to(folder)):sha(f) for f in folder.rglob('*') if f.is_file()})
    dump(folder/'receipt.json',receipt)
    note(which,'complete',round(receipt['elapsed_s'],2),receipt['peak_bytes'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['qwen06','qwen8']);p.add_argument('--subdir',default='raw')
    a=p.parse_args();run(a.model,OUT/a.subdir/a.model)
