"""Paired adaptation in native Qwen3. Independent increments per Q/K/V and routed task.
Deltas are all zero at t=0. Every gradient is divided by the total effective minibatch."""
from paired import *
from static import variants
import itertools
T=160
POINTS=np.arange(0,T+1,20)
RULES={'tuned':'','weighted':'','QK':'QK','V':'V','all':'QKV','unified':'','Vhalf':'QKV','hash':'QKV'}
RATES=(5e-5,2e-4,8e-4)
def dataset():
    rows,idx,_=flowset('qwen06',False)
    assert len(rows)==832
    train=[];dev=[];test=[]
    rng=np.random.default_rng(14140)
    def split(ii,n):
        group=[rows[j]['group'] for j in ii]
        order=list(dict.fromkeys(group));rng.shuffle(order)
        return ([j for j,g in zip(ii,group) if g in order[:n]],[j for j,g in zip(ii,group) if g not in order[:n]])
    for rel in REL:
        a,b=split(idx['train_'+rel],7);assert len(a)==28 and len(b)==12
        train.append(a);dev.extend(b);test.extend(idx['test_'+rel].tolist())
    cd,ct=split(idx['copy_test'].tolist(),21)
    # No task shares any document component with either of its held-out splits.
    split_data=dict(train=np.asarray(train),dev=np.asarray(dev),test=np.asarray(test),
                    common=idx['copy'],common_dev=np.asarray(cd),common_test=np.asarray(ct))
    def docs(keys,key):return {rows[z][key] for k in keys for z in split_data[k].flatten()}
    for key in ['group','page','otherpage']:
        one,two,three=[docs((a,b),key) for a,b in [('train','common'),('dev','common_dev'),('test','common_test')]]
        assert not (one&two or one&three or two&three),key
    base=[dict(line=r['line'],fact=r['fact'],group=r['group'],order=r['order'],rel=r['stratum'],kind=r['kind']) for r in rows]
    # Hash the stable document component; do not hash a candidate continuation.
    hashed=np.array([int(hashlib.sha256(('14140/'+r['group']).encode()).hexdigest()[:8],16)<2**30 for r in rows],int)
    seq=variants(*records('qwen06')[:2])
    index={}
    for r in seq:
        index[r['line'],r['mode'],r['cand']]=len(rows)
        rows.append(dict(**r,query=len(r['ids'])-r['n'],target_id=r['target'][0],distractor_id=0))
    def useset(ii):
        out=[]
        for j in ii:
            r=rows[j]
            for mode in ['orig','swap','neutral']:
                for cand in (0,1):
                    k=index[r['line'],mode,cand]
                    if mode=='orig' and not cand:
                        assert rows[k]['ids'][:len(r['ids'])]==r['ids'] and r['target_id']==rows[k]['target'][0]
                    out.append(k)
        return np.array(out)
    for label in ('test','dev'):split_data[label+'_v']=useset(split_data[label])
    return rows,split_data,base,hashed

def make_stream(seed,db):
    rng=np.random.default_rng(seed)
    c=rng.choice(db['common'],(T,12))
    t=np.array([rng.choice(a,T) for a in db['train']]).T
    return np.concatenate((c,t),axis=1)

@torch.no_grad()
def full(e,ii,params):
    # Results per arm per sequence are joint candidate NLLs. First-token check against e.forward.
    narm=next(iter(params.values())).shape[0]
    out=[]
    for jj in parts(ii,max(4,74//narm)):
        h,ix,a,n=e.hidden(jj,params)
        idx=[(j,len(e.rows[k]['ids'])-e.rows[k]['n']+p,t) for j,k in enumerate(jj) for p,t in enumerate(e.rows[k]['target'])]
        u,v,y=np.asarray(idx).T
        vv=torch.as_tensor(v,device='cuda')
        uu=torch.as_tensor(u,device='cuda')
        true=torch.as_tensor(y,device='cuda')
        x=e.net.norm(h.view(a,n,*h.shape[1:])[:,uu,vv])
        ce=F.cross_entropy(F.linear(x.reshape(-1,e.width),e.weight).float(),true.repeat(a),reduction='none').view(a,-1)
        seq=torch.zeros(a,n,device='cuda')
        seq.index_add_(1,uu,ce)
        start=torch.as_tensor(np.where(np.diff(u,prepend=-1)!=0)[0],device='cuda')
        out.append(torch.stack([seq,ce[:,start]],dim=-1))
    return torch.cat(out,1).cpu().numpy()

def assign(which):
    if which=='random':return [['hash']]
    return [['tuned','weighted','QK','V','all']]
def init(e,settings):
    # Shape [arms, block dimension] for each input family. Shared blocks have equal values.
    n=len(settings);rates={};flag={}
    for b in 'QKV':
        rates[b]=torch.tensor([z[1 if b!='V' else 2] for z in settings],device='cuda')[:,None]
        flag[b]=torch.tensor([b in RULES[z[0]] for z in settings],device='cuda')[:,None]
    factor=torch.tensor([3 if z[0]=='weighted' else 1 for z in settings],device='cuda')[:,None]
    scale=torch.tensor([.5 if z[0]=='Vhalf' else 1. for z in settings],device='cuda')[:,None]
    return (e.empty(n=n),e.empty(n=n)),(rates,flag,factor,scale)
def step(e,par,rule,ii,hashed=None):
    lr,sep,factor,scale=rule
    ix=ii[:12] if hashed is None else ii[hashed[ii]==0]
    iy=ii[12:] if hashed is None else ii[hashed[ii]==1]
    gc0=e.empty(n=next(iter(par[0].values())).size(0))
    l1,g1=e.lossgrad(ix,par[0]) if len(ix) else (None,gc0)
    l2,g2=e.lossgrad(iy,par[1]) if len(iy) else (None,gc0)
    denom=len(ii);w=len(ix)/denom;z=len(iy)/denom
    loss=(l1.sum(1) if len(ix) else 0)+(l2.sum(1) if len(iy) else 0)
    val=loss/denom
    p0={};p1={}
    for b in 'QKV':
        shift0=lr[b]*w*g1[b]
        shift1=lr[b]*z*factor*g2[b]
        if b=='V':shift1=shift1*scale
        both=par[0][b]-(shift0+shift1)
        p0[b]=torch.where(sep[b],par[0][b]-shift0,both)
        p1[b]=torch.where(sep[b],par[1][b]-shift1,both)
    return (p0,p1),val,len(iy)

def eval_split(e,par,db,split,hashed,behavior):
    c,t=db['common_'+split],db[split]
    if hashed is None:
        cp=e.eval(c,par[0],max(3,72//len(par[0]['Q'])))[0]
        tp=e.eval(t,par[1],max(3,72//len(par[1]['Q'])))[0]
        if behavior:
            fa=full(e,db[split+'_v'],par[1]).reshape((len(tp),len(t),3,2,2))
    else:
        cp=np.empty((1,len(c)));tp=np.empty((1,len(t)));fa=np.empty((1,len(t),3,2,2))
        for i in range(2):
            ic=hashed[c]==i;it=hashed[t]==i
            if ic.any():cp[:,ic]=e.eval(c[ic],par[i])[0]
            if it.any():
                tp[:,it]=e.eval(t[it],par[i])[0]
                if behavior:fa[:,it]=full(e,db[split+'_v'].reshape(len(t),-1)[it].flatten(),par[i]).reshape(1,it.sum(),3,2,2)
    if behavior:
        assert np.max(np.abs(tp-fa[:,:,0,0,1]))<.0003
        return cp,tp,fa
    return cp,tp

def flat(par):
    return {f'{i}{b}':x for i,u in enumerate(par) for b,x in u.items()}
def recover(state):
    return tuple({b:state[f'{j}{b}'] for b in 'QKV'} for j in range(2))
def rcheck(e,db,d):
    d.mkdir()
    settings=[('tuned',.0002,.0002),('QK',.0002,.0002),('Vhalf',.0002,.0002)]
    stream=make_stream(14142,db)
    par,rule=init(e,settings)
    initval=e.lossgrad(stream[0],e.empty())[1]
    p,l0,_=step(e,par,rule,stream[0]);q,l1,_=step(e,p,rule,stream[1])
    assert max(float(torch.norm(p[0][b][0]+.0002*initval[b][0])/torch.norm(p[0][b][0])) for b in 'QKV')<.001
    for b in 'QKV':
        assert torch.equal(p[0][b][0],p[1][b][0])
        assert (b=='V')==torch.equal(p[0][b][1],p[1][b][1])
    save_state(d/'first.pt',flat(p),1,.0002,stream,settings=settings)
    re=torch.load(d/'first.pt',map_location='cuda',weights_only=False)
    assert re['subsequent_targets']==16
    r,l2,_=step(e,recover(re['parameters']),rule,re['indices'][1])
    err=max(float((x-flat(r)[b]).abs().max()) for b,x in flat(q).items());assert err<1e-6
    write_events(d,[l0[0].item()],.0002,16,label='reload')
    write_events(d,[l2[0].item()],.0002,16,label='reload',start=1)
    assert event_check(d,'reload',2,16)
    eval_split(e,par,db,'dev',None,True)
    dump(d/'pass.json',dict(steps=2,targets=32,tags=True,lossdiff=abs((l2-l1).max().item()),delta=err,common=12,tail=4))
def group(e,db,hashed,spec,split,phase,folder,random=False):
    tic=time.time()
    folder.mkdir()
    arr=make_stream(phase,db)
    hashidx=hashed if random else None
    params,rule=init(e,spec)
    behavior=split=='test'
    count=[];outs=[];loss=[]
    for t in range(T+1):
        if t%20==0:
            rec=eval_split(e,params,db,split,hashidx,behavior)
            outs.append(rec)
            if t and t<T:
                save_state(folder/('step%d.pt'%t),flat(params),t,dict(per_arm=spec),arr,settings=spec,lr_key='settings',seed=phase)
        if t==T:break
        params,q,c=step(e,params,rule,arr[t],hashidx)
        count.append(c);loss.append(q)
    l=torch.stack(loss).T.cpu().numpy();assert np.isfinite(l).all()
    data={key:np.stack(x,1) for key,x in zip(['public','tail','full'],zip(*outs))}
    assert all(np.isfinite(x).all() for x in data.values())
    for i,(tag,qkv,v) in enumerate(spec):
        name=tag+'_'+str(qkv)+'_'+str(v)
        write_events(folder,l[i],qkv,16,label=name,extra={'updates/lr_v_tail':v*(.5 if tag=='Vhalf' else (3 if tag=='weighted' else 1)),
           'updates/lr_qk_tail':qkv*(3 if tag=='weighted' else 1),'updates/lr_v_common':v})
        assert event_check(folder,name,T,16)
    np.savez_compressed(folder/'scores.npz',**data,steps=POINTS,indices=arr,train=l,load=np.array(count))
    save_state(folder/'final.pt',flat(params),T,dict(per_arm=spec),arr,settings=spec,lr_key='settings',seed=phase)
    dump(folder/'conditions.json',dict(settings=spec,split=split,targets=16*T,updates=T,seed=phase,random=random,branch1=np.mean(count)/16,
         peak=torch.cuda.max_memory_allocated(),sha=sha(folder/'scores.npz'),state=sha(folder/'final.pt'),wall=time.time()-tic))
    note(folder.name,'done',len(spec),round(time.time()-tic,1))
    return data

def score(dev,settings):
    rows=[]
    for j,(tag,qk,v) in enumerate(settings):
        pub=dev['public'][j].astype(float)
        delta=pub-pub[0]
        md=delta.mean(1).max();fr=(delta>.1).mean(1).max()
        tail=dev['tail'][j]
        rows.append(dict(tag=tag,qk=qk,v=v,initial=float(tail[0].mean()),last=float(tail[-3:].mean()),
              max_public=float(md),fraction=float(fr),pass_guard=bool(md<=.01 and fr<=.05),
              violation=max(md-.01,fr-.05,0.)))
    return rows
def decide(results):
    chosen=[];log={}
    for tag in ['unified','tuned','weighted','QK','V','all']:
        elig=[r for r in results if (tag==r['tag'] or (tag=='unified' and r['tag']=='tuned' and r['qk']==r['v']))]
        r=min(elig,key=lambda z:(z['violation'],z['last'],z['qk']+z['v'],z['qk']))
        log[tag]=r;chosen.append((tag,r['qk'],r['v']))
    gain=log['tuned']['initial']-log['tuned']['last']
    chosen.append(('Vhalf',log['all']['qk'],log['all']['v']))
    chosen.append(('hash',log['all']['qk'],log['all']['v']))
    return dict(dev_gain=gain,settings=chosen,by_arm=log)
def run(dest,smokeonly=False,prior=None):
    folder=WORK/dest;folder.mkdir()
    seed()
    rows,db,base,hashed=dataset()
    e=Native('qwen06',19,rows)
    dump(folder/'index.json',dict(source={str(f):sha(f) for f in (Path(__file__),Path(__file__).with_name('paired.py'),Path(__file__).with_name('static.py'))},
       samples=base,arrays={k:v.tolist() for k,v in db.items()},hashed=hashed.tolist(),device=torch.cuda.get_device_name(),model=CONFIG['checkpoints']['qwen06'],
       layer=19,eval_steps=POINTS.tolist(),train=16*T,full_lengths={s:[rows[i]['n'] for i in db[s+'_v']] for s in ['dev','test']}))
    setup_smoke(e,folder/'native')
    rcheck(e,db,folder/'reload')
    note('checked',len(rows),len(db['common_dev']),len(db['common_test']))
    if smokeonly:return
    log=[]
    if not prior:
        for task in ('tuned','weighted','QK','V','all'):
            grid=[(task,a,b) for a in RATES for b in RATES]
            result=group(e,db,hashed,grid,'dev',14141,folder/('tune_'+task))
            log+=score(result,grid)
        fcsv(folder/'search.csv',log)
        choices=decide(log)
    else:choices=json.load(open(WORK/prior/'chosen.json'))
    dump(folder/'chosen.json',choices)
    note('locked',choices['settings'],choices['dev_gain'])
    for s in range(14151,14159):
        group(e,db,hashed,choices['settings'][:-1],'test',s,folder/f'trial_{s}')
        group(e,db,hashed,choices['settings'][-1:],'test',s,folder/f'rand_{s}',True)
    dump(folder/'complete.json',dict(seq=e.nseq,finished=time.time(),ntrial=8,train_per_trial=16*T,groups=len(list(folder.glob('*/conditions.json')))))
if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='smoke',sys.argv[3] if len(sys.argv)>3 else None)
