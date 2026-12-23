"""H15. Read only the main thread's traces and weights. Independent output path."""
from pathlib import Path
import sys, time, json, os
import numpy as np
import torch
from engine import setup, start, from_part, gpu, native_sdpa, merge, npdict, cos
from natural import mkpanel

def yield_device():
    # Yield between short batches whenever the main study has a local Python process.
    def occupied():
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                cmd=p.read_bytes().split(b'\0')
                if int(p.parent.name)==os.getpid() or b'python' not in cmd[0]: continue
                if any(b'1221_loopstudy/' in s and s.endswith(b'.py') for s in cmd):return True
            except (FileNotFoundError,PermissionError,ProcessLookupError): pass
        return False
    t=time.time()
    while occupied():
        time.sleep(3)
        if time.time()-t>1800:raise TimeoutError('Mainline still active')
    if time.time()-t>1:print('yielded',round(time.time()-t,1),flush=True)

def norm(x):
    return x.norm(dim=-1,keepdim=True).clamp_min(1e-8)

def matched(x,ref):
    return x*(norm(ref)/norm(x))

def restrict(mixer,hist,keep,ref):
    # Source indices e,0,...,7 are preserved. Original TokMix weights sum to 9.
    s=torch.stack([hist[i] for i in keep],dim=-2)
    w=s.float() @ mixer.dirs[8].float()/mixer.d**0.5+mixer.offs[8,list(keep)].float()
    return matched((s*w.softmax(-1)[...,None]).sum(-2),ref)

def random_chord(x,other):
    # Same length AND same angle away from original on a uniformly random tangent.
    v=x/norm(x)
    a=(other*v).sum(-1,keepdim=True)
    noise=torch.randn_like(x)
    ortho=noise-v*(noise*v).sum(-1,keepdim=True)
    return v*a+matched(ortho,other-v*a)

def variants(p,ask,verify):
    s=p.s
    assert len(s)==9 and p.x.shape[1]<=256
    n=p.n
    ma,mf=n.tok_mixer_attn,n.tok_mixer_ffn
    a=ma(8,s); f=mf(8,s)
    aa,af=n.tokmix_alpha_attn[8],n.tokmix_alpha_ffn[8]
    def zn(m):return n.n1[8](p.z+aa*m)
    def mo(h,m):return h+n.ffn(n.n2[8](h+af*m),8,n.shared_stage_map[8])
    def qread(z):return native_sdpa(p.project_q(8,z),p.k,p.v,p.m8)
    def state(z,r):return p.z+p.project(8,z,r)
    def qbranch(m):return p.after_read(qread(zn(m)))
    qc,fc=[restrict(k,s,[8],r) for k,r in [(ma,a),(mf,f)]]
    zc=zn(qc);rc=qread(zc)
    hc=state(zc,rc)
    hs={'A':p.h8,'B':p.after_read(p.r7),'Q':p.after_read(rc),
        'gate':mo(state(zc,p.r8),f),'att':mo(hc,f),'ffn':mo(p.d,fc),
        'both':mo(hc,fc),'gate_old':mo(state(zc,p.r7),f)}
    ends=[0,8]
    ae=restrict(ma,s,ends,a);fe=restrict(mf,s,ends,f)
    ze=zn(ae); re=qread(ze)
    hs['ends']=mo(state(ze,re),fe)
    hs['Qends']=p.after_read(re)
    z0=zn(torch.zeros_like(a))
    hs['off']=mo(state(z0,qread(z0)),torch.zeros_like(f))
    hs['Qoff']=p.after_read(qread(z0))
    for key,keep in [('no_early',[0,5,6,7,8]),('no_mid',[0,1,2,3,4,8])]:
        hs[key]=qbranch(restrict(ma,s,keep,a))
    extra={'qangle':(1-cos(p.q[8],p.project_q(8,zc))).mean(1),
           'relative_a':(norm(a*aa)/norm(p.z)).squeeze(-1),'relative_f':(norm(f*af)/norm(p.d)).squeeze(-1)}
    if ask:
        rows=torch.arange(len(p.x),device=p.x.device)
        hs['wrongQ']=p.after_read(native_sdpa(p.q[8][rows^1],p.k,p.v,p.m8))
        for name,mask in [('other',1),('phrase',8)]:
            new=[v[rows^mask] for v in s[:-1]]+[s[-1]]
            mx=matched(ma(8,new),a)
            hs[name]=qbranch(mx)
            extra['dist_'+name]=(norm(mx-a)/norm(a)).squeeze(-1)
            if name=='other':
                hs['rand']=qbranch(random_chord(a,mx))
                hs['ffn_other']=mo(p.d,matched(mf(8,new),f))
                hs['gate_other']=mo(state(zn(mx),p.r8),f)
    if verify:
        assert (restrict(ma,s,range(9),a)-a).abs().mean()<1e-5
        assert (norm(qc)-norm(a)).abs().mean()<1e-5
        assert (native_sdpa(p.q[7],p.k,p.v,p.m8)-p.r7).abs().mean()<1e-4
        assert (mo(state(zn(a),qread(zn(a))),f)-p.h8).abs().mean()<1e-4
        assert (p.finish(hs['A'])-p.h9).abs().mean()<1e-4
        print('replay error',p.err,'alphas',float(aa),float(af),flush=True)
    return p.finish_many(hs,block=3),extra

def batch(p,labels,y,verify):
    post,extra=variants(p,y is None,verify)
    out={}
    for k,h in post.items():
        lp=p.logits(h).log_softmax(-1)
        out[k]=lp[:,0,labels] if y is None else -lp.gather(-1,y[...,None]).squeeze(-1)
    return npdict({**out,**extra})

@torch.inference_mode()
def run():
    o,r=map(Path,sys.argv[1:3])
    assert o.resolve()!=r.resolve()
    setup()
    torch.cuda.set_per_process_memory_fraction(.32)
    panel=json.loads((o/'questions.json').read_text())
    labels=gpu(json.loads((o/'labels.json').read_text())['labels'])
    assert len(panel)==2048
    for i,d in enumerate(panel):
        for mask,changed in [(1,'q'),(8,'phrase')]:
            b=panel[i^mask]
            assert all((d[k]!=b[k])==(k==changed) for k in ['q','phrase','both','style','order','g'])
            assert len(d['ids'])==len(b['ids']) and d['ids'][:d['suffix']]==b['ids'][:b['suffix']]
    for case in sys.argv[3:]:
        yield_device()
        net,f=start(case)
        for kind in ['ask','web','news']:
            dest=r/f'{case}_{kind}.npz'
            if dest.exists():continue
            t=time.time()
            ask=kind=='ask'
            n,b=(2048,128) if ask else (256,16)
            if not ask:
                ids=np.load(o/f'data_test_{kind}.npz')['ids'][:n]
                assert ids.shape==(256,145)
            ref=np.load(o/(f'ask_{case}.npz' if ask else f'raw_test_{kind}_{case}.npz'))
            chunks=[]
            for i in range(0,n,b):
                yield_device()
                if ask:p,y=from_part(net,f,panel[i:i+b],i==0),None
                else:
                    p,y=mkpanel(net,f,gpu(ids[i:i+b]),i==0)
                    assert np.array_equal(y.cpu().numpy(),ref['target'][i:i+b])
                row=batch(p,labels,y,i==0)
                for k in (['A','B','wrongQ'] if ask else ['A','B']):
                    diff=np.abs(row[k]-ref['q8' if k=='wrongQ' else k][i:i+b])
                    assert diff.mean()<.001,(case,kind,k,diff.mean())
                chunks.append(row)
                del p
            merge(dest,chunks)
            print(case,kind,n,'seconds',round(time.time()-t,2),'peak GB',round(torch.cuda.max_memory_allocated()/1e9,3),flush=True)
        del net,f
        torch.cuda.empty_cache()
if __name__=='__main__':run()
