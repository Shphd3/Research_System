from core import *
def films(seed):
    return [x for x in map(json.loads,(V/'facts.jsonl').read_text().splitlines()) if x['seed']==seed]
def questions(fs,types=('A','B')):
    return [dict(fact=x['fact'],answer=x['answer'],aliases=x.get('aliases',[]),form=k,prompt=x[k]) for x in fs for k in types]
def oldset(key):
    return [dict(fact=x['fact'],answer=x['answer'],form='old',prompt=x['question']+'\nAnswer:') for x in load(V/'roles.json')['old'][key]]
@torch.no_grad()
def greedy(m,rows,a=None,limit=16):
    # Fresh independent contexts. Left padded, explicit positions and causal mask for every cache step.
    t0=time.monotonic()
    raw=[encode(x['prompt']) for x in rows];lens=[len(x) for x in raw];n=max(lens)
    lengths=torch.tensor(lens,device='cuda')
    tokens=torch.tensor([[0]*(n-len(s))+s for s in raw],device='cuda')
    cache=DynamicCache(config=m.config)
    out=[];gt=[]
    hits=[]
    if a and a.manual:
        hits=[(b,n-lens[b]+j,k) for b,j,k in slots(raw,a.tab['lookup'])]
        assert all(rows[b]['form'] in ('A','B','prefix') and j==n-1 for b,j,k in hits)
        assert len(hits)==sum(x['form'] in ('A','B','prefix') for x in rows)
    def apply(mod,args,value):
        delta,stat=a.apply(args[0],hits if not out else [])
        if 'g' in stat and not out:gt.append(stat['g'][:,-1].clone())
        return value+delta
    hook=m.block.register_forward_hook(apply) if a else None
    try:
        ix=torch.arange(n+limit,device='cuda')
        for t in range(limit):
            h=m.embed[tokens];pos=ix[:n+t][-h.shape[1]:]
            ids=(pos[None,:]-(n-lengths[:,None])).clamp_min(0)
            mask=(ix[None,None,None,:n+t]>=n-lengths[:,None,None,None]) & (ix[None,None,None,:n+t]<=pos[None,None,:,None])
            rot=m.rope(h,ids)
            for layer in m.layers:h=layer(h,position_embeddings=rot,position_ids=ids,attention_mask=mask,past_key_values=cache,use_cache=True,cache_position=pos)
            logits=F.linear(m.norm(h[:,-1]),m.embed)
            tokens=logits.argmax(-1,keepdim=True);out.append(tokens)
        assert torch.isfinite(logits).all()
    finally:
        if hook:hook.remove()
    strings=tok.decode_batch(torch.cat(out,1).tolist(),skip_special_tokens=False)
    gates=gt[0].tolist() if gt else [None]*len(rows)
    return [dict(fact=x['fact'],form=x['form'],gate=g,**answer(s,x)) for s,x,g in zip(strings,rows,gates)],time.monotonic()-t0
@torch.no_grad()
def teach(m,rows,tab=None):
    q=[encode(x['prompt']) for x in rows];y=[encode(' '+x['answer']) for x in rows]
    seq=[p+t[:-1] for p,t in zip(q,y)]
    pos=[(b,len(p)-1+i,tok) for b,(p,t) in enumerate(zip(q,y)) for i,tok in enumerate(t)]
    hit=slots(seq,tab['lookup']) if tab else []
    return m.cache(padded(seq),64),torch.tensor(pos,device='cuda').T,hit,torch.tensor(list(map(len,y)),device='cuda')
@torch.no_grad()
def loss(m,data,a=None,swap=None):
    h,(b,j,y),hit,n=data
    hs,aux=forward(m,h,a,hit,swap)
    val=F.cross_entropy(F.linear(hs[b,j],m.embed),y,reduction='none')
    # Assign each answer its own mean even when the spelling uses more tokens.
    return (torch.bincount(b,weights=val,minlength=len(n))/n).tolist(),aux
@torch.no_grad()
def make_table(m,fs,seed):
    seq=[encode(x['prefix']) for x in fs]
    _,x=forward(m,m.cache(padded(seq)))
    Z=x['c'][range(12),[len(s)-1 for s in seq]]@m.v
    return tables(seed,fs,Z)
def eligible(m,key):
    roles=load(V/'roles.json');seeds=roles['dev' if key=='fit' else 'confirm']
    old=oldset(key);oldres,t=greedy(m,old)
    nll,_=loss(m,teach(m,old))
    known=sum(x['exact'] for x in oldres)
    dump(OUT/'old.json',dict(scores=oldres,nll=nll,known=known,seconds=t))
    counts=[];tablog=[]
    for seed in seeds:
        fs=films(seed);q=questions(fs,('A','B','prefix'))
        results,t=greedy(m,q)
        cold=[x['fact'] for i,x in enumerate(fs) if not any(r['exact'] for r in results[3*i:3*i+2])]
        counts.append(len(cold));dump(OUT/f'start{seed}.json',dict(scores=results,cold=cold,seconds=t))
        table=make_table(m,fs,seed)
        for typ in ('sentence','A','B'):
            seq=[encode(x[typ]) for x in fs];hits=slots(seq,table['lookup'])
            assert hits==[(i,len(encode(x['prefix'] if typ=='sentence' else x[typ]))-1,i) for i,x in enumerate(fs)],hits
        assert not slots([encode(x['prompt']) for x in old],table['lookup'])
        dump(OUT/f'table{seed}.json',table)
        tablog.append(sha(OUT/f'table{seed}.json'))
    report=dict(eligible=(known>=12 and min(counts)>=8),role=key,old_known=known,old_n=len(old),cold=counts,tables=tablog)
    dump(OUT/'eligibility.json',report);print(report)

