"""Incremental vs. batched probability equivalence, cache footprint, measured decode speed."""
from util import *
from confirm import move_prior,restore
from stream import Decoder
import torch,sys

def full(m,x,bias,idx=None):
    parts=move_prior(m.predict(x),bias)
    public=parts[0].exp()
    gate=parts[1] if parts[1] is not None else torch.ones((*x.shape,1),device=x.device)
    return m.distribution(parts,x,idx),gate,parts[2],public

@torch.inference_mode()
def check(m,x,y,bias,bf=False):
    dec=Decoder(m,len(x),bias=bias)
    with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf):
        p,g,a,q=full(m,x,bias)
        ps=[];gs=[];qs=[];ad=[]
        for i,w in enumerate(x.T):
            pred,gate,attn,public=dec.step(w)
            ps.append(pred);gs.append(gate);qs.append(public)
            if a is not None:
                ad.append((a[:,:,i,:i+1]-attn).abs().max())
    p1=torch.stack(ps,1)
    g1=torch.stack(gs,1)
    q1=torch.stack(qs,1)
    assert torch.isfinite(p1).all() and torch.allclose(p1.sum(-1),torch.ones_like(y).float(),atol=1.e-5)
    def score(v):return -v.gather(-1,y[...,None]).clamp_min(1.e-30).log().mean()
    out=dict(bias=bias,bf16=bf,batch=len(x),length=x.shape[1],cache_bytes=dec.cache_bytes(),
        max_mix=float((p1-p).abs().max()),max_prior=float((g1-g).abs().max()),
        max_public=float((q1-q).abs().max()),max_address=float(torch.stack(ad).max()) if ad else 0.,
        top_disagreement=float((p1.argmax(-1)!=p.argmax(-1)).float().mean()),
        mean_tv=float(.5*(p1-p).abs().sum(-1).mean()),
        mean_tv_public=float(.5*(q1-q).abs().sum(-1).mean()),
        full_nll=float(score(p)),cached_nll=float(score(p1)))
    return out

@torch.inference_mode()
def bench(m,rows,bias=0.,n=5):
    # Batches contain predetermined inputs from DEV. Includes Python dispatch and GPU execution.
    x=rows[:,:256].T.contiguous()
    B=x.shape[1]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        dec=Decoder(m,B,bias=bias)
        spans=[]
        for rep in range(n+1):
            dec.reset()
            start=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True)
            for pos,token in enumerate(x):
                if pos==128:start.record()
                dec.step(token)
            stop.record()
            stop.synchronize()
            if rep>0:spans.append(start.elapsed_time(stop)/128.)
    return dict(cache_bytes=dec.cache_bytes(),batch=B,step_ms_median=float(np.median(spans)),
           step_ms=spans,aggregate_tps=B*1000/float(np.median(spans)),timed_positions='129-256 inclusive, one-indexed')

def run(stage,seed,tag,mode='verify'):
    timed=mode=='timed'
    assert mode in ('timed','verify')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    train=ROOT/'remote'/stage/'results/train'
    manifest=json.load(open(train/'manifest.json'))
    dev=ROOT/'text/dev.npy'
    assert sha(dev)==json.load(open(ROOT/'text/manifest.json'))['files']['dev.npy']
    docs=torch.tensor(np.load(dev)[:32].astype(np.int64),device='cuda')
    result={}
    out=ROOT/tag
    out.mkdir()
    for name in ['decode_study.py','expert.py','model.py','stream.py']:shutil.copy(HERE/name,out/name)
    for arm in ('dense','one','gridpast1','risk_all_10_gridpast1'):
        key=f's{seed}_{arm}'
        assert sha(train/key/'final.pt')==manifest['files'][key+'/final.pt']
        m=restore(train/key)
        answer=dict(checkpoint=manifest['files'][key+'/final.pt'])
        if timed:answer['bench']=[bench(m,docs[:n]) for n in (1,32)]
        else:
            answer['checks']=[check(m,docs[:8,:256],docs[:8,1:],b,low)
                   for b in ([0.,-1.] if m.arm=='gridpast1' else [0.]) for low in [False,True]]
        result[arm]=answer
        print(arm,json.dumps(answer),flush=True)
    save(out/'results.json',result)
    seal(out,dict(stage=stage,seed=seed,mode=mode,torch=torch.__version__,device=torch.cuda.get_device_name()))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])

