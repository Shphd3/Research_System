"""Locked evaluation. Every deployable prediction uses prefix information only."""
import sys,subprocess,math
import torch
from util import ROOT,HERE,save,seal,sha,np,json,os,shutil,Path
from calibrate import diagnose,load_stats,shift
from transfer import create
from measure import summarize_text

def move_prior(parts,b):
    base,gate,a=parts
    if gate is None or b==0:return parts
    mult=math.exp(b)
    weight=torch.cat([gate[...,:1],gate[...,1:]*mult],-1)
    return base,weight/weight.sum(-1,keepdim=True),a

def restore(path):
    record=json.load(open(path/'metrics.json'))
    assert sha(path/'final.pt')==record['checkpoint']['sha256']
    ck=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
    assert ck['tokens']==record['budget'] and ck['step']==record['updates']
    m=create(**ck['config']['arch'])
    m.load_state_dict(ck['model'])
    m.trusted_inputs=True
    return m.cuda().eval()

@torch.no_grad()
def speed(m,data,bias):
    # Prefill plus readout at the final input position. No decode cache.
    row=data[:32,:-1]
    pos=torch.full((len(row),),row.size(1)-1,device=row.device,dtype=torch.long)
    def one():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            parts=m.predict(row)
        return m.distribution(move_prior(parts,bias),row,pos)
    for _ in range(4):one()
    torch.cuda.synchronize()
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    msecs=[]
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        start.record()
        for _ in range(10):one()
        end.record()
        end.synchronize()
        msecs.append(start.elapsed_time(end)/10.)
    return dict(median_ms=float(np.median(msecs)),values=msecs,batch=len(row),width=row.shape[1],
                max_alloc_GB=torch.cuda.max_memory_allocated()/1e9)

@torch.no_grad()
def causality(m,rows,bias):
    x=rows[:4,:-1]
    t=111
    other=x.clone();other[:,t:]=(x[:,t:]+123)%m.vocab
    with torch.autocast('cuda',dtype=torch.bfloat16):
        full=move_prior(m.predict(x),bias)
        changed=move_prior(m.predict(other),bias)
    q=torch.full((len(x),),t-1,device=x.device,dtype=torch.long)
    delta=(m.distribution(full,x,q)-m.distribution(changed,other,q)).abs().amax()
    assert delta<1.e-5
    return float(delta)

def collect(d):
    return {k:torch.cat(v).cpu().numpy() for k,v in d.items()}

@torch.no_grad()
def novel_position(base,x,y,rare):
    """Ex post diagnostic. No unseen type can receive pointer mass.
    Rare is used here only for reporting, after making the unconditional forecasts.
    """
    B,T,V=base.shape
    assert rare.dtype==torch.bool and rare.shape==(V,)
    positions=torch.arange(T,device=x.device)
    first=x.new_full((B,V),T)
    first.scatter_reduce_(1,x,positions[None].expand_as(x),reduce='amin',include_self=True)
    first=first.masked_fill(~rare[None],-1)
    allowed=first[:,None,:]>positions[None,:,None]
    cand=base.masked_fill(~allowed,-torch.inf)
    gold=base.gather(-1,y.unsqueeze(-1))
    return dict(novel_logmass=cand.logsumexp(-1),novel_top=cand.argmax(-1).short(),
                novel_rank=(1+torch.sum(cand>gold,-1,dtype=torch.int32)).short())

@torch.no_grad()
def score(m,rows,bias,layout=None,flags=(),batch=32,rare=None):
    d={}
    ablated=bool(flags)
    def push(**kw):
        for k,v in kw.items():d.setdefault(k,[]).append(v)
    check=0.
    for start in range(0,len(rows),batch):
        doc=rows[start:start+batch]
        x,y=doc[:,:-1],doc[:,1:]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            parts=m.predict(x,disable=flags)
            shifted=move_prior(parts,bias)
            calibrated=m.target(shifted,x,y)
            if ablated:
                push(raw_loss=-m.target(parts,x,y),cal_loss=-calibrated)
                continue
            raw,post,by=m.target(parts,x,y,details=True)
            fixed_parts=move_prior(parts,-1.)
            protected=m.target(fixed_parts,x,y) if parts[1] is not None else raw
        gate=parts[1] if parts[1] is not None else torch.ones_like(post)
        if start==0:
            # Posteriors appear here only to verify an identity, after making both forecasts.
            want=shift(-raw.double().cpu().numpy(),gate[...,0].double().cpu().numpy(),
                       post[...,0].double().cpu().numpy(),bias)
            check=float(np.abs(want+calibrated.cpu().numpy()).max())
            assert check<1.e-4,check
        p=m.distribution(parts,x)
        raw_top=p.argmax(-1)
        if start==0:
            assert float((p.sum(-1)-1.).abs().max())<1.e-5
            assert float((p.gather(-1,y[...,None]).squeeze(-1)-raw.exp()).abs().max())<1.e-5
        del p
        if bias!=0 and parts[1] is not None:
            pc=m.distribution(shifted,x)
            cal_top=pc.argmax(-1)
            if start==0:
                assert float((pc.gather(-1,y[...,None]).squeeze(-1)-calibrated.exp()).abs().max())<1.e-5
            del pc
        else:cal_top=raw_top
        if parts[1] is not None:
            p_fix=m.distribution(fixed_parts,x)
            fixed_top=p_fix.argmax(-1)
            if start==0:
                assert float((p_fix.gather(-1,y[...,None]).squeeze(-1)-protected.exp()).abs().max())<1.e-5
            del p_fix
        else:fixed_top=raw_top
        if layout is None:
            if rare is not None:push(**novel_position(parts[0],x,y,rare))
            push(fixed_loss=-protected,fixed_top=fixed_top.short())
            push(raw_loss=-raw,cal_loss=-calibrated,base_loss=-by[...,0],
                 raw_top=raw_top.short(),cal_top=cal_top.short(),base_top=parts[0].argmax(-1).short(),
                 public=gate[...,0],responsibility=post[...,0])
            if parts[1] is not None:
                a=parts[2]
                # Conditional likelihood given the aggregate pointer branch. EVAL audits only.
                g=gate[...,1:]
                cond=g/g.sum(-1,keepdim=True).clamp_min(1.e-35)
                push(memory_y=(cond*by[...,1:].exp()).sum(-1),memory_prior=g.sum(-1))
                avg=(a*gate[...,1:].transpose(1,2)[...,None]).sum(1)
                value,index=avg.max(-1)
                push(address=index.short(),address_mass=value.half())
        else:
            meta=layout[start:start+batch]
            p=torch.arange(1,doc.size(1),device=x.device)[None,:]
            mask=(p>=meta[:,:1])&(p<meta[:,1:2])
            assert mask.sum()==(meta[:,1]-meta[:,0]).sum()
            push(fixed_loss=(-protected*mask).sum(-1),fixed_hit=((fixed_top==y)|~mask).all(-1))
            push(raw_loss=(-raw*mask).sum(-1),cal_loss=(-calibrated*mask).sum(-1),
                 base_loss=(-by[...,0]*mask).sum(-1),
                 raw_hit=((raw_top==y)|~mask).all(-1),cal_hit=((cal_top==y)|~mask).all(-1),
                 base_hit=((parts[0].argmax(-1)==y)|~mask).all(-1))
        del parts,shifted
    result=collect(d)
    assert all(np.isfinite(v).all() for v in result.values())
    return result,check

def cloze_stats(r,layout):
    m=layout[:,2].astype(bool)
    out={}
    for k,v in [('all',np.ones_like(m)),('seen',m),('new',~m)]:
        z={key:float(a[v].mean(dtype=np.float64)) for key,a in r.items()}
        out[k]=dict(n=int(v.sum()),**z)
    return out

def ingest(stage,which,root=None):
    if root is None:root=ROOT/'remote'/stage/'results'
    return root/'train'/which

def select(stage,arms,seed,path):
    dense=load_stats(ingest(stage,f's{seed}_dense')/'dev.npz')
    plan={}
    for arm in arms:
        name=f's{seed}_{arm}'
        d=diagnose(load_stats(ingest(stage,name)/'dev.npz'),dense)
        plan[name]=d['selected_bias']
        save(path/(name+'.json'),d)
    return plan

def worker(stage,index):
    torch.cuda.set_device(index)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    home=ROOT/'remote'/stage
    out=home/'results/eval'
    jobs=json.load(open(out/'biases.json'))
    spec=json.load(open(home/'release'/(stage+'.json')))
    def tensor(folder,name):
        return torch.tensor(np.load(ROOT/folder/(name+'.npy')).astype('int64'),device='cuda')
    trainset=spec.get('data','text')
    docs=tensor(spec.get('eval_source',trainset),'eval')
    types=tensor(trainset,'groups')
    labels=types[docs[:,1:]].byte().cpu().numpy()
    repeated=torch.cat([(row[:,1:,None]==row[:,None,:-1]).tril().any(-1) for row in docs.split(128)]).cpu().numpy()
    cloze=spec.get('cloze_source','corpus_cloze')
    judge=tensor(cloze,'examples')
    layout=tensor(cloze,'layout')
    for i,(name,bias) in enumerate(jobs.items()):
        if i%len(spec['queues'])!=index:continue
        arm=name.split('_',1)[1]
        src=ingest(stage,name)
        dst=out/name;dst.mkdir()
        m=restore(src)
        check=causality(m,docs,bias)
        timings=speed(m,docs,bias)
        r,gap=score(m,docs,bias,rare=(types>=2))
        np.savez(dst/'text.npz',**r)
        def stats(r):
            return {key[:-5]:summarize_text(dict(loss=v,seen=repeated,bucket=labels))
                    for key,v in r.items() if key.endswith('_loss')}
        info=dict(arm=arm,bias=bias,checkpoint_sha=sha(src/'final.pt'),next_distribution_shift=check,
                  calibration_error=gap,throughput=timings,text=stats(r),device=index,gpu=torch.cuda.get_device_name())
        del r
        l,_=score(m,judge,bias,layout=layout)
        np.savez(dst/'cloze.npz',**l)
        info['cloze']=cloze_stats(l,layout.cpu().numpy())
        info['cuts']={}
        for flags in spec.get('cuts',{}).get(arm,[]):
            r,_=score(m,docs,bias,flags=flags)
            info['cuts']['+'.join(flags)]=stats(r)
            del r
        save(dst/'metrics.json',info)
        print(index,name,'done',flush=True)
        del m

def main(stage):
    base=ROOT/'remote'/stage
    out=base/'results/eval'
    out.mkdir();(out/'dev_selection').mkdir()
    spec=json.load(open(base/'release'/(stage+'.json')))
    choices={}
    arms=sum(spec['queues'],[])
    assert 'dense' in arms and len(set(arms))==len(arms)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        decisions=[pool.submit(select,stage,arms,seed,out/'dev_selection') for seed in spec['seeds']]
        for d in decisions:choices.update(d.result())
    save(out/'biases.json',choices)
    # No EVAL batches are loaded until after every DEV-based decision is durable.
    workers=[]
    for gpu in range(len(spec['queues'])):
        with (out/f'gpu{gpu}.log').open('x') as stream:
            workers.append(subprocess.Popen([sys.executable,'-u',str(HERE/'confirm.py'),stage,str(gpu)],
                                            stdout=stream,stderr=subprocess.STDOUT))
    code=[p.wait() for p in workers]
    assert not any(code),code
    assert len(list(out.glob('s*/metrics.json')))==len(choices)
    seal(out,dict(stage=stage,training_runs=len(choices),purpose='held out'))
if __name__=='__main__':
    if len(sys.argv)==2:main(sys.argv[1])
    else:worker(sys.argv[1],int(sys.argv[2]))

