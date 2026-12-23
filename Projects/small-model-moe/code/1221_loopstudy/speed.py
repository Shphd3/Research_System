"""Paired CUDA-graph microbenchmarks. BF16 history, FP32 projection. Only one step in a local reference decoder."""
from engine import *
from decode_kernel import devread,checkread,METHODS
from stats import write
from flash_attn import flash_attn_func
import flash_attn,triton,random,copy
def prepare(p,n):
    a=copy.copy(p)
    a.s=[v[:n] for v in p.s]
    for k in ['c','sn','m9','m8','z','xn','k','v','r7','h8']:setattr(a,k,getattr(p,k)[:n])
    a.q={j:s[:n] for j,s in p.q.items()}
    return a
def flash(q,k,v0,v1,r,mode):
    count=round(k.size(2)*METHODS[mode][2])
    def read(x):
        return flash_attn_func(q.transpose(1,2),k[:,:,-count:].transpose(1,2),x[:,:,-count:].transpose(1,2),causal=False).transpose(1,2)
    return torch.cat([read(v0) if METHODS[mode][0] else r[...,:128],read(v1)],-1)
def makecall(p,ctx,mode,impl,stage):
    orig_q,k,v0,v1,r=ctx
    def call():
        if stage=='raw':q=orig_q
        else:
            xn=p.an(8,p.z,p.s)
            q=p.project_q(8,xn).to(torch.bfloat16).contiguous()
        if impl=='fa2':
            out=flash(q,k,v0,v1,r,mode)
        else:
            out=devread(q,k,v0,v1,r,mode,paired=impl.startswith('pair'),warps=int(impl[-1]))
        if stage=='raw':return out
        return p.z+p.project(8,xn,out.float())
    return call
def timed(funcs,iters,rounds):
    graphs={}
    results={}
    for name,op in funcs.items():
        for _ in range(5):op()
        stream=torch.cuda.current_stream()
        stream.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            for it in range(iters):tmp=op()
        graphs[name]=graph,tmp
        for _ in range(3):graph.replay()
        stream.synchronize()
    for j in range(rounds):
        events=[]
        order=list(funcs)
        random.shuffle(order)
        for key in order:
            g,_=graphs[key]
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            g.replay()
            start.record();g.replay();end.record()
            events.append((key,start,end))
        torch.cuda.synchronize()
        for name,a,b in events:results.setdefault(name,[]).append(a.elapsed_time(b)*1000./iters)
    return results
def summarize(meta,vals):
    return {**meta,'median_us':float(np.median(vals)),'p10':float(np.quantile(vals,.1)),'p90':float(np.quantile(vals,.9))}
def evaluate(p,y,n,o,l,rows,checks,pilot,reps):
    p=prepare(p,n)
    k=p.k.bfloat16().contiguous()
    v0,v1=[z.bfloat16().contiguous() for z in p.v.chunk(2,-1)]
    old=p.r7.bfloat16().contiguous()
    q=p.q[8].bfloat16().contiguous()
    ctx=q,k,v0,v1,old
    T=p.k.size(2)
    common=dict(batch=n,length=T)
    ops={};choices={}
    for mode in METHODS:
        reference=checkread(*ctx,mode)
        for impl in ['single4','single8','pair4','pair8']+(['fa2'] if mode in ['full','half','allF','recentF'] else []):
            call=makecall(p,ctx,mode,impl,'raw')
            out=call().float()
            err=float((out-reference).norm()/reference.norm())
            absolute=float((out-reference).abs().max())
            checks.append(dict(**common,mode=mode,impl=impl,relative=err,absolute=absolute))
            assert torch.isfinite(out).all() and err<.01,(mode,impl,err)
            ops[(mode,impl)]=call
    tune=timed(ops,8,9)
    for (mode,impl),vs in tune.items():
        pilot.append(summarize(dict(**common,mode=mode,impl=impl),vs))
    for mode in METHODS:choices[mode]=min((impl for m,impl in ops if m==mode),key=lambda k:np.median(tune[mode,k]))
    # Independent rounds following backend selection. Always report a matched-implementation comparison as well.
    for stage in ['raw','attn']:
        selected=[(mode,impl) for mode in METHODS for impl in dict.fromkeys([choices[mode],'single8','pair8'])]
        funcs={(m,k):makecall(p,ctx,m,k,stage) for m,k in selected}
        measured=timed(funcs,16 if stage=='raw' else 8,31)
        for (m,k),vals in measured.items():
            for group in ['selected','single8','pair8']:
                if k!=(choices[m] if group=='selected' else group):continue
                ref=measured[('full',choices['full'] if group=='selected' else group)]
                ratio=np.array(vals)/np.array(ref)
                meta=dict(**common,mode=m,impl=k,stage=stage,series=group)
                rows.append(summarize(dict(**meta,paired_ratio=np.median(ratio),ratio_p10=np.quantile(ratio,.1),ratio_p90=np.quantile(ratio,.9)),vals))
                for j,t in enumerate(vals):reps.append(dict(**meta,round=j,us=t,ratio=ratio[j]))
        print(common,stage,choices,{m:round(np.median(measured[m,k]),3) for m,k in choices.items()},flush=True)
    if n==64:
        # Local causal continuation on the actual 64 contexts. No extrapolation to full-prompt traffic.
        for m,k in choices.items():
            raw=makecall(p,ctx,m,k,'raw')().float()
            exact=checkread(*ctx,m)
            vecs=[]
            for u in [raw,exact]:
                post=p.finish(p.after_read(u))
                z=p.logits(post).log_softmax(-1)
                vecs.append(z.gather(2,y[:,:,None]))
            print('output check',T,m,k,float((vecs[0]-vecs[1]).abs().mean()),flush=True)
    write(l/'timings.csv',rows);write(l/'kernel_checks.csv',checks)
    write(o/'timing_pilot.csv',pilot);write(o/'timing_reps.csv',reps)
@torch.inference_mode()
def run():
    o,l=map(Path,sys.argv[1:3])
    setup()
    random.seed(183)
    net,f=start('base-15259')
    info=dict(device=str(torch.cuda.get_device_properties(0)),torch=str(torch.__version__),cuda=torch.version.cuda,triton=triton.__version__,flash=flash_attn.__version__,timed_reps=31,
              history='bf16',projection='fp32',seed=183,workload='fixed pointers, warm, preallocated cache, one query per document')
    print(info,flush=True)
    (l/'hardware.json').write_text(json.dumps(info,indent=2))
    rows=[];checks=[];pilot=[];reps=[]
    for s,t in [('extra',128),('far',256)]:
        data=gpu(np.concatenate([np.load(o/f'data_{s}_{d}.npz')['ids'][:32,:t+1] for d in ['web','news']]))
        p=Replay(net,f,data[:,:t].contiguous(),gpu([t-1]*64),True)
        for n in [1,16,64]:
            evaluate(p,data[:,t:t+1],n,o,l,rows,checks,pilot,reps)
if __name__=='__main__':
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):run()
