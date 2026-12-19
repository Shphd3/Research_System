"""Full trajectories. Access to the eligibility denominator stays in the auditor."""
from measure import *
defgrid=[(1e-5,0.),(3e-5,0.),(.0001,0.),(.0003,0.),(.0005,0.),(.001,0.)]
auto=list(itertools.product([1e-5,.0001,.0005],[.0001,.001]))
def train_data(m,seed,fs,web,tab):
    seq=load(V/f'{seed}.json')
    batches=[]
    for k,docs in enumerate(seq):
        t=[(fs[i]['tokens'] if s=='film' else web[i])[:n+1] for s,i,n in docs]
        mask=[s=='film' for s,i,n in docs for _ in range(n)]
        n=12 if k<64 and k%2==0 else 0
        h,y,valid,hits=makebatch(m,t,n,tab)
        assert [(b,i) for b,j,i in hits]==[(b,i) for b,(s,i,k) in enumerate(docs) if s=='film']
        batches.append(((h,y,valid,hits),torch.tensor(mask,device='cuda') if n else None))
    return batches
def web_data(m,web,name):
    ids=load(V/'web_ids.json')[name]
    p=torch.tensor(np.stack([web[i] for i in ids]),device='cuda',dtype=torch.long)
    return m.cache(p[:,:-1],batch=64),p[:,1:].flatten()
@torch.no_grad()
def web_nll(m,w,a):
    h,ys=w
    losses=[]
    for ih,iy in zip(h.split(32),ys.split(2048)):
        hs,_=forward(m,ih,a)
        losses.append(F.cross_entropy(F.linear(hs.flatten(0,1),m.embed),iy,reduction='none'))
    v=torch.cat(losses);assert len(v)==16384 and torch.isfinite(v).all()
    return v.double().mean().item()
@torch.no_grad()
def swap_test(m,a,fs,q,tab,own,source):
    g=torch.tensor([r['gate'] for r in source],device='cuda')
    nb={k:v for i,j in tab['pairs'] for k,v in [(i,j),(j,i)]}
    order=sorted(range(12),key=lambda i:fs[i]['fact'])
    nxt=dict(zip(order,order[1:]+order[:1]))
    h,v,hit,n=teach(m,q)
    b=torch.arange(len(q),device='cuda')
    j=torch.tensor([len(encode(x['prompt']))-1 for x in q],device='cuda')
    rec=dict(borrow_from=dict(neighbor=nb,cycle=nxt),original=loss(m,(h,v,hit,n),a)[0],source=g.tolist())
    for name,x in [('self',dict(enumerate(range(12)))),('neighbor',nb),('cycle',nxt)]:
        swap=b,j,g[[x[i//2] for i in range(24)]]
        rec[name]=loss(m,(h,v,hit,n),a,swap)[0]
    return rec
@torch.no_grad()
def diagnostic(m,a,key):
    pairs=load(V/'roles.json')['relation'][key]
    queries=[dict(prompt=x['prompt'],answer=x['target']['answer'],fact=x['fact'],form='double') for x in pairs]
    queries.extend(dict(prompt='Passages:\n'+x['target']['sentence']+'\n\nQuestion: '+x['target']['question']+'\nAnswer:',answer=x['target']['answer'],fact=x['fact'],form='single') for x in pairs if x['order']==0)
    return greedy(m,queries,a)[0]


def run(m,mode):
    gate=load(Path('gate.json'));dev=mode=='dev'
    entry=Path(gate['entry'])
    assert gate['ready'] and load(entry/'eligibility.json')['eligible']
    key='fit' if dev else 'eval';rid=int(os.environ['GPU_ID'])
    notes=load(V/'roles.json');seeds=notes['dev' if dev else 'confirm']
    old=oldset(key)
    raw=np.load(V/'web.npz');web={int(k):line.tolist() for k,line in zip(raw['docs'],raw['ids'])}
    w=web_data(m,web,'sae_dev' if dev else 'replicate');olddata=teach(m,old)
    baseweb=web_nll(m,w,None);baseold=loss(m,olddata)[0]
    dump(OUT/f'base{rid}.json',dict(web=baseweb,old=baseold,diagnostic=diagnostic(m,None,key)))
    count=0
    for b,seed in enumerate(seeds):
        fs=films(seed);q=questions(fs);src=questions(fs,('prefix',));other=questions(films(seeds[b-1]))
        tab=load(entry/f'table{seed}.json');assert sha(entry/f'table{seed}.json')==load(entry/'eligibility.json')['tables'][b]
        # Verify no accidental background table hit. Route training on the valid contexts only.
        if not dev and b%4!=rid:continue
        for hits in (slots([encode(x['prompt']) for x in old],tab['lookup']),slots([web[i][:-1] for i in load(V/'web_ids.json')['sae_dev' if dev else 'replicate']],tab['lookup'])):assert not hits
        batches=train_data(m,seed,fs,web,tab)
        for idx,name in enumerate(['D','S','Rnd','Same','Ideal','L','P','G']):
            grid=auto if name in ('L','P','G') else defgrid
            for gi,(lr,rlr) in enumerate(grid):
                if dev and (idx*6+gi)%4!=rid:continue
                if not dev and gi!=gate['selected'][name]:continue
                path=OUT/str(seed)/name/str(gi);path.mkdir(parents=True)
                cp=path/'checkpoints';cp.mkdir();snap=path/'weights_only';snap.mkdir()
                torch.cuda.reset_peak_memory_stats()
                start=time.monotonic();a=Branch(m,name,seed,lr,rlr,tab);log=Log(path)
                dump(path/'config.json',dict(arm=name,seed=seed,lr=lr,rlr=rlr,gi=gi,source=sha(Path('code.sha256')),valid=1024,initial=sha(V/'streams.sha256'),gpu=rid))
                save_state(cp/'0.pt',a.state(0));events=[];measurements=[]
                for r in range(1,34):
                    for k in (range(2*r-1,2*r+1) if r<=32 else range(65,73)):
                        (h,y,v,ht),mask=batches[k-1]
                        row=update(a,(h,y,v,ht if a.manual else []),k,mask)
                        log.record(a,row);events.append(row)
                    if r in (1,2,4,8,16,32,33):save_state(cp/f'{k}.pt',a.state(k))
                    else:save_state(snap/f'{k}.pt',dict(step=k,D=a.D.detach(),B=a.B.detach()))
                    # Current model answers its own panel and the previous panel's prompts.
                    questions_all=q+(other if not a.manual else [])+(src if r in (8,32,33) else [])+old
                    answers,seconds=greedy(m,questions_all,a)
                    with torch.no_grad():
                        nll,_=loss(m,olddata,a)
                        web_loss=web_nll(m,w,a)
                    rec=dict(r=r,step=k,tokens=k*1024,answers=answers,old=nll,web=web_loss,seconds=seconds)
                    measurements.append(rec)
                    if r==32 and a.learn:dump(path/'swap.json',swap_test(m,a,fs,q,tab,answers[:24],answers[48:60]))
                    if r in (1,8,16,24,32,33):
                        dump(path/'events.json',events);dump(path/'measurements.json',measurements)
                        print('progress',seed,name,gi,k,k*1024,row['lm'],web_loss,round(time.monotonic()-start,2),flush=True)
                    if r in (32,33):dump(path/f'diagnostic{r}.json',diagnostic(m,a,key))
                log.close()
                dump(path/'done.json',dict(counts=check_events(path,72,73728),seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),train_seconds=sum(x['seconds'] for x in events)))
                count+=1
        del batches
    assert count==(24 if dev else 16)
    dump(OUT/f'rank{rid}.json',dict(done=count))
