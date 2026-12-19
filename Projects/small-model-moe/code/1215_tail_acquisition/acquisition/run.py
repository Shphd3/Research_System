"""Single head, full-parameter, paired acquisition and exact next-token accounting."""
import argparse,copy,os,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.extend([str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2]/'1215_attention_update_allocation')])
import tiny
tiny.HEADS=1
from synthetic import init,warm,evaluate as reference
from world import World,IDX,VOCAB
from telemetry import write_json
from .streams import suite,check
from .net import copies,clone,forward,evaluate,step,test_equivalence
from .evidence import digest,read,table,events,persist,recover,waiting

ROOT=Path('/data/250010109/MoE_Router/experiments')
R1=ROOT/'1215_single_head/r1'
device=os.getenv('DEVICE','cuda')
rank=int(os.getenv('GPU_ID',0))
if device=='cuda':
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
torch.set_float32_matmul_precision('highest')
torch.set_num_threads(2)


def setup(seed,folder,stage):
    w=World(seed,device)
    if stage=='dev':
        d=R1/str(seed)/'warm'
        parent=read(d/'manifest.json')
        for field in ('bank','answers','stream','rare','discovery','words'):
            assert w.manifest()[field]==parent[field]
        s=torch.load(d/'warm.pt',map_location=device,weights_only=True)
        assert s['seed']==seed and s['step']==256 and s['tokens']==229376
        model=init(seed,device)
        model.load_state_dict(s['model'])
    else:
        d=folder/'warm'
        model=warm(w,d)
    ev=reference(model,w)
    orig=read(d/'warm.json')['scores']
    for key in ('macro_acc','old_acc','old','tail'):
        assert abs(ev[key]-orig[key])<1e-5
    write_json(folder/'start.json',dict(seed=seed,parent=digest(d/'warm.pt'),scores=ev))
    assert ev['old_acc']>=.95 and ev['macro_acc']<=.05,('unqualified pretraining',seed,ev)
    return w,model


def require_head(heads):
    assert heads==1


def preflight(w,seq,model):
    def reject(func):
        try:
            func()
        except AssertionError:
            return
        raise ValueError('corruption not rejected')
    sample={k:v[0] for k,v in seq.items()}
    for field,alt in [('goal',sample['goal'][0]//4*4+3),('A',(sample['A'].flat[0]+64)%768)]:
        mutable=copy.deepcopy(sample)
        mutable[field].flat[0]=alt
        reject(lambda:check(w,mutable))
    reject(lambda:require_head(4))
    assert waiting([0,1,1,1,0])==4 and waiting([0]*62+[1,1])==65
    ids=w.bank[:40:4]
    swapped=ids.clone()
    swapped[:,12:]=swapped[:,12:].roll(1,0)
    def safe(a,b):
        assert (a[:,:12]-b[:,:12]).abs().max()<1e-5
    a,b=model(ids[:,:-1]),model(swapped[:,:-1])
    safe(a,b)
    bad=b.detach().clone()
    bad[:,11,0]+=1
    reject(lambda:safe(a,bad))
    return test_equivalence(model,ids)


def batch_stats(p,ids):
    with torch.no_grad():
        out=evaluate(p,ids)
        return out


def regular(w,p):
    ids=w.bank.reshape(192,4,15)[w.reg_t].reshape(-1,15)
    data=[]
    for q in range(0,ids.size(0),60):
        a=ids[q:q+60]
        data.append(evaluate(p,a[None].expand(len(next(iter(p.values()))),-1,-1))[:,:,:2])
    scores=torch.cat(data,dim=1).reshape(-1,150,4,2)
    return torch.cat([scores[:,:,:3].mean((1,2)),scores[:,:,3].mean(1)],dim=1)


def train_arm(w,model,seq,folder,stage,arm,eta,manifest):
    smoke=stage=='smoke'
    targets=seq['target']
    length=4 if smoke else 64
    n=len(targets)
    ids=w.bank.reshape(192,4,15)[torch.tensor(targets,device=device)]
    goal=w.bank[torch.tensor(seq['goal'],device=device)]
    batches={a:w.bank[torch.tensor(seq[a],device=device)] for a in 'AB'}
    paths=[folder/str(z)/arm/str(eta) for z in targets]
    for dest in paths:
        dest.mkdir(parents=True)
    meta=[dict(seed=int(w.seed),target=int(z),arm=arm,lr=eta,manifest_sha256=manifest) for z in targets]
    p=copies(model,n)
    tape=[]
    def test(params):
        return evaluate(params,ids)
    def interval(params,source,r):
        return [step(params,batches[source][:,r,j],eta) for j in range(3)]
    def update(params,r):
        return step(params,goal[:,r:r+1],eta/13)
    tok,inc=(14,1) if arm=='C' else (560,4)
    current=test(p)
    valid={0:regular(w,p)}
    rounds=[]
    resumed=None
    for r in range(length):
        previous=current
        value=update(p,r)
        tape.append((14,eta/13,value))
        after=test(p)
        shadow=torch.zeros_like(after[:,3,0])
        if arm=='A' and r<8:
            candidate=clone(p)
            interval(candidate,'B',r)
            shadow=test(candidate)[:,3,0]-after[:,3,0]
            if smoke:
                duplicate=clone(p)
                interval(duplicate,'A',r)
        if arm!='C':
            for v in interval(p,arm,r):
                tape.append((182,eta,v))
        current=test(p)
        if smoke and arm=='A':
            assert all(torch.equal(p[k],duplicate[k]) for k in p)
        if arm=='C':
            assert torch.equal(after,current)
        end=r+1
        if smoke and r==2:
            assert all(torch.equal(p[k],resumed[k]) for k in p)
            assert torch.equal(value,control_loss)
        if end in (8,16,32,48,64,length):
            valid[end]=regular(w,p)
        rounds.append(torch.cat([previous[:,3],after[:,3],current[:,3],shadow[:,None],
                                 current[:,:3,1].mean(1,keepdim=True)],1))
        if end==length//2:
            persist(p,paths,end,inc*end,tok*end,meta)
            if smoke:
                resumed=clone(p)
                control_loss=update(resumed,end)
                if arm!='C':
                    interval(resumed,arm,end)
                p=recover(paths,end,device)
    persist(p,paths,length,length*inc,length*tok,meta,True)
    values=torch.stack(rounds,1).detach().cpu().numpy()
    curves={j:x.detach().cpu().numpy() for j,x in valid.items()}
    raw=torch.stack([v for _,_,v in tape],1).cpu().numpy()
    assert np.isfinite(values).all() and np.isfinite(raw).all()
    rows=[]
    for i,path in enumerate(paths):
        trace=[(m,lr,float(x)) for (m,lr,_),x in zip(tape,raw[i])]
        events(path,trace,verify=smoke or i==0)
        rr=[]
        hit=[]
        for j,x in enumerate(values[i],1):
            l0,c0,p0,g0,l1,c1,p1,g1,l2,c2,p2,g2,shadow,seen=map(float,x)
            gain=l0-l1
            harm=l2-l1
            assert abs(l0-l2-(gain-harm))<1e-5
            hit.append(int(c2))
            row=dict(**meta[i],epoch=j,tokens=j*tok,pre=l0,immediate=l1,post=l2,
                     pre_hit=int(c0),immediate_hit=int(c1),post_hit=int(c2),
                     pre_word=VOCAB[int(p0)],immediate_word=VOCAB[int(p1)],post_word=VOCAB[int(p2)],
                     pre_gap=g0,immediate_gap=g1,post_gap=g2,post_prob=float(np.exp(-l2)),
                     pre_prob=float(np.exp(-l0)),immediate_prob=float(np.exp(-l1)),
                     G=gain,D=harm,net=gain-harm,shadow=shadow if j<=8 and arm=='A' else '',
                     train_acc=seen,streak3=int(j>=3 and all(hit[-3:])))
            rr.append(row)
        table(path/'rounds.csv',rr)
        guard={str(j):c[i].tolist() for j,c in curves.items()}
        s=dict(**meta[i],R=waiting(hit),first=waiting(hit,1),five=waiting(hit,5),
               success=int(waiting(hit)<=length),before=rr[0]['pre'],start_hit=rr[0]['pre_hit'],
               first_loss=rr[0]['immediate'],reg=guard[str(length)][1],reg_test=guard[str(length)][3],
               final_acc=hit[-1],D=float(np.mean([r['D'] for r in rr[:8]])),
               G=float(np.mean([r['G'] for r in rr[:8]])),
               replay=float(np.mean([r['D']-r['shadow'] for r in rr[:8]])) if arm=='A' else 0.,
               final_loss=rr[-1]['post'],steps=length*inc,tokens=length*tok,train_loss=trace[-1][-1])
        rows.append(s)
        write_json(path/'result.json',dict(**s,regular_by_round=guard))
    return rows


def execute(stage,seed,folder,rates):
    start=time.monotonic()
    folder.mkdir(parents=True,exist_ok=False)
    w,model=setup(seed,folder,stage)
    smoke=stage=='smoke'
    seq=suite(w,smoke)
    require_head(tiny.HEADS)
    if smoke:
        err=preflight(w,seq,model)
    np.savez_compressed(folder/'streams.npz',**seq)
    manifest=folder/'manifest.json'
    write_json(manifest,dict(world=w.manifest(),numpy=np.__version__,torch=str(torch.__version__),
        stage=stage,streams=digest(folder/'streams.npz'),assessment='template 3, slot 11',
        training='templates 0 to 2; bank index = 4 * cell + template',heads=1))
    records=[]
    for eta in rates:
        base=[]
        for arm in 'ABC':
            rows=train_arm(w,model,seq,folder,stage,arm,eta,digest(manifest))
            now=[r['first_loss'] for r in rows]
            if not base:
                base=now
            assert np.allclose(base,now,rtol=0,atol=1.e-5)
            records.extend(rows)
            print('finished',stage,seed,eta,arm,'paths',len(rows),'tokens per path',rows[0]['tokens'],
                  'finite train NTP',rows[0]['train_loss'],'seconds',round(time.monotonic()-start,1),flush=True)
    table(folder/'scores.csv',records)
    if smoke:
        write_json(folder/'smoke.json',dict(error=err,paired=True,restore=True,events=True,n=len(records)))
        print('smoke PASS',device,err)
    (folder/'DONE').touch()


if __name__=='__main__':
    import shutil,tempfile
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',required=True,choices=['smoke','dev','confirm'])
    ap.add_argument('--config',default='acquisition/frozen.json')
    ap.add_argument('--study',default='E03')
    args=ap.parse_args()
    assert args.study=='E03'
    root=Path(os.environ['OUT'])
    config=read(args.config)
    print('runtime',torch.__version__,np.__version__,device,rank,flush=True)
    rates=config['rates']
    if args.stage=='smoke':
        seeds=[config['engineering']]
        rates=[.03]
    if args.stage=='dev':
        seeds=config['development'][rank::4]
    if args.stage=='confirm':
        selection=read(root/'selection.json')
        assert selection['eligible']
        rates=[selection['eta']]
        seeds=config['confirmation'][rank::4]
    for seed in seeds:
        with tempfile.TemporaryDirectory(prefix='acquire-') as local:
            temp=Path(local)/str(seed)
            dest=root/args.stage/str(seed)
            try:
                execute(args.stage,seed,temp,rates)
            finally:
                if temp.exists():
                    shutil.copytree(temp,dest,ignore=shutil.ignore_patterns('DONE'))
                    if (temp/'DONE').exists():
                        (dest/'DONE').touch()
