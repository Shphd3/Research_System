"""Forensic replay of four pre-specified E09 collapse episodes. Never tune or reuse these trajectories."""
from common import *
from e09data import ALL,PLANS,load_world,VERSIONS
from e08data import VOCAB
from e09model import Writes,clone
from e05 import t,state
from acquisition.evidence import events
from synthetic import init
from telemetry import store_rng
CASES=[(2027010109,'Rotated','Col1',32,46),(2027010101,'Native','Hit2',0,26),
       (2027010111,'Native','Prob3',0,1),(2027010112,'Native','Col1',0,1)]
STEPS=[(0,1),(1,13),(14,13),(27,13)]
def root():
    return ROOT/'e09/confirm/r01/confirm'
def refs():
    return {m['path']:m['sha256'] for k in ('analysis','ckpt')
             for m in jload(ROOT/f'registry/{k}_cl_e09_confirm_20261216_r01.json')['members']}
def ready(w,z,rule,r,paths):
    loc=root()/str(w.seed)
    def get(path):
        assert sha(path)==paths[str(path)],path
        return torch.load(path,map_location=w.device,weights_only=False)
    s=get(loc/rule/'e32.pt')
    assert s['world']==w.seed and s['step']==5376 and s['variant']==rule
    m=init(w.seed,w.device)
    if r==32:return Writes.restore(w,z,m,s)
    assert r==0
    warm=get(loc/'warm/warm.pt')
    assert warm['seed']==w.seed and warm['tokens']==229376
    m.load_state_dict(warm['model'])
    return Writes(w,m,z,s['bases'])
def group(k):
    if k.endswith(('.q.weight','.k.weight')):return 2
    if k.endswith(('.v.weight','.o.weight')):return 4
    return 8
def packet(p):
    return {**p.save(),'model':clone(p.p),'D':p.D.detach().clone(),'counts':p.calls.clone()}
def score(p,ids):
    return p.evaluate(ids)[0].cpu().numpy()
@torch.no_grad()
def mix(p,x,y,ids,idx):
    out=[]
    def choose(a,b,bit):
        if k>=16:return a+(.5 if k==16 else .25)*(b-a)
        return b if k&bit else a
    for k in range(18):
        p.D=choose(x['D'],y['D'],1)
        p.p={name:choose(a,y['model'][name],group(name)) for name,a in x['model'].items()}
        out.append(score(p,ids)[idx])
    p.D=y['D'];p.p=y['model']
    return np.stack(out)
def sanity(device,dst):
    seed,rule,arm,r,_=CASES[0]
    w,z=load_world(seed,device);i=ALL.index(arm)
    a=ready(w,z,rule,r,refs())
    b=ready(w,z,rule,0,refs())
    bank=t(z['bank'][1].reshape(-1,15),w);held=bank[3::4]
    d=t(z['joint'][r,0],w)
    x=packet(a);pre=score(a,held)[i]
    cut=torch.as_tensor(z['stop'][:,r,0,:1],device=device)
    a.step(bank[d[:1]],False,cut);y=packet(a);post=score(a,held)[i]
    m=mix(a,x,y,held,i)
    assert np.array_equal(m[0],pre) and np.array_equal(m[15],post) and np.isfinite(m).all()
    assert not np.array_equal(m[0],m[15])
    assert (b.D==0).all() and b.calls.sum()==0 and b.p['head.weight'].shape==x['model']['head.weight'].shape
    dst.mkdir(parents=True)
    write(dst/'probe.json',dict(device=device,ok=True,changes=float(np.max(abs(m[15,:,0]-m[0,:,0])))))
    print('probe',device,'success')
def evidence(stage,rank,device,where):
    seed,rule,arm,start,end=CASES[rank]
    dst=where/stage/str(seed);dst.mkdir(parents=True)
    w,z=load_world(seed,device);idx=ALL.index(arm)
    paths=refs()
    p=ready(w,z,rule,start,paths)
    path=root()/str(seed)/rule/'measure.npz'
    assert sha(path)==paths[str(path)]
    rec=np.load(path)
    bank=t(z['bank'][VERSIONS.index(rule)].reshape(-1,15),w);held=bank[3::4]
    tr=bank[t(z['joint'],w)]
    stop=torch.as_tensor(z['stop'],device=device)
    expected=rec['history'];train=rec['train_ce'];rate=rec['train_lr']
    checked=[];traces=[];meas=[];updates=[];best=None
    assert np.all(expected[idx,:end,w.reg,1].mean(0)>=.5)
    assert expected[idx,end,w.reg,1].mean()<.5
    def check(key,u,v):
        assert u.shape==v.shape
        diff=int((u!=v).sum());mx=float(np.max(np.abs(u.astype(float)-v.astype(float))))
        checked.append(dict(key=key,n=u.size,changed=diff,max=mx))
        if diff:
            write(dst/'failed_check.json',checked)
            raise AssertionError((key,diff,mx))
    h=score(p,held)
    check('start',h,expected[:,start])
    for r in range(start,end):
        target=r==end-1
        if target:meas.append(h[idx])
        audit=[]
        for j,b in enumerate(tr[r]):
            for part,(s,n) in enumerate(STEPS):
                step=r*168+4*j+part+1
                tokens=560*(r*42+j)+14+182*part
                if target:before=packet(p)
                spec,v=p.step(b[s:s+n],s>0,stop[:,r,j,s:s+n])
                traces.append(spec)
                if target:
                    audit.append(v)
                    after=score(p,held)[idx]
                    shift=float(after[w.reg,0].astype(float).mean()-meas[-1][w.reg,0].astype(float).mean())
                    meas.append(after)
                    updates.append([step,tokens,j,part,n,shift])
                    if best is None or shift>best[0]:
                        best=(shift,len(meas)-1,before,packet(p),b[s:s+n].cpu().numpy(),step,tokens)
        h=score(p,held)
        check('history'+str(r+1),h,expected[:,r+1])
        got=torch.stack(traces[-168:],-1).cpu().numpy()
        check('loss'+str(r+1),got[0],train[:,168*r:168*(r+1)])
        check('lr'+str(r+1),got[1],rate[:,168*r:168*(r+1)])
        if target:
            a=torch.cat(audit,-1).reshape(3,27,42,40).cpu().numpy()
            for k,field in enumerate(['stopped','prob','magnitude']):check(field,a[k],rec[field][:,r])
        if (r+1)%4==0 or target:print('exact',seed,r+1,step,'total targets',tokens,'CE',got[0].mean(),flush=True)
    seq=np.stack(meas)
    shift,cursor,x,y,inputs,step,tokens=best
    assert cursor==np.argmax(np.array(updates)[:,-1])+1
    for order,st in enumerate((x,y)):
        st['variant']=rule
        inc=len(inputs)*14
        state(st,dst/('after.pt' if order else 'before.pt'),seed,'P3',step-1+order,tokens-inc*(1-order),
                dict(completed_steps=step-1+order,epoch=end,within=cursor-1+order),device)
    out=mix(p,x,y,held,idx)
    check('pre',out[0],seq[cursor-1]);check('post',out[15],seq[cursor])
    assert np.isfinite(out).all()
    np.savez_compressed(dst/'step.npz',native=seq,mix=out,updates=np.array(updates),batch=inputs,old=w.reg,rare=w.rare)
    table=torch.stack(traces,-1).cpu().numpy()
    for ai,name in enumerate(ALL):
        loc=dst/name;loc.mkdir()
        events(loc,[(182 if j%4 else 14,float(lr),float(ce)) for j,(ce,lr) in enumerate(zip(table[0,ai],table[1,ai]))])
    write(dst/'done.json',dict(world=seed,arm=arm,rule=rule,begin=start,end=end,step=step,absolute_targets=tokens,cursor=cursor,
        max_rise=shift,checks=checked,steps=len(traces),targets=23520*(end-start),which=idx,
        phrase=[' '.join(VOCAB[n] for n in x) for x in inputs],peak=torch.cuda.max_memory_allocated() if device=='cuda' else 0))
    print('DONE',seed,rule,arm,'step',step,'increase',shift,flush=True)
if __name__=='__main__':
    d=setup()
    dest=Path(os.environ['OUT'])
    if sys.argv[1]=='smoke':sanity(d,dest/'smoke')
    else:
        assert sys.argv[1]=='audit' and jload(D/'gate.json')['ready']
        assert [list(x) for x in CASES]==jload(D/'gate.json')['cases']
        evidence('audit',int(os.environ['GPU_ID']),d,dest)
