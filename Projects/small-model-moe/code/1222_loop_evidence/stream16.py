"""Independent incremental check. The decoding step consumes only persistent cache tensors, t and the new input.
No online training. This readable Python reference intentionally rematerializes full temporaries.
"""
from live16 import *
from model import softcap_sdpa
from analysis16 import dump
from time import perf_counter
GLOBAL=('k4','f4','k7','f7','v0')
SMALL=('k0','k1','f1','k2','f2')
def names(mode):
    keys=list(GLOBAL+SMALL)
    if mode in ['solve','writer','writerTable']:keys.remove('f7')
    if mode in ['writer','writerTable']:
        keys.remove('k4');keys.remove('k7');keys.extend(['x4','x7'])
    if mode in ['table','writerTable']:keys.remove('v0');keys.append('id')
    return keys
def prune(cache,mode):
    return {k:(cache[k][...,-256:,:] if k in SMALL else cache[k]).clone(memory_format=torch.contiguous_format) for k in names(mode)}
def bytes_used(cache,mode,n,T):
    expect=(5*min(T,256)*512+T*(512*sum(k in names(mode) for k in GLOBAL)+384*sum(k in names(mode) for k in ['x4','x7'])+int('id' in cache)))*4*n
    assert all(q.is_contiguous() and q.element_size()==4 for q in cache.values())
    actual=sum(q.untyped_storage().nbytes() for q in cache.values())
    assert actual==expect,(actual,expect,mode)
    return actual
def prefill(net,forward,ids):
    g=forward.__globals__
    flex=g['_flex_attn_compiled'];old=net._proj_kv
    c={'id':ids.int()[...,None]};tokens=[]
    def wrap(z,co,si,wk,wv,t,j):
        if t in [4,7]:c['x'+str(t)]=z
        return old(z,co,si,wk,wv,t,j)
    def hook(q,k,v,score_mod,block_mask,enable_gqa):
        t=len(tokens);tokens.append(t)
        if t in [0,1,2,4,7]:
            c['k'+str(t)]=k
            if t:c['f'+str(t)]=v[...,128:]
            else:c['v0']=v
        return flex(q,k,v,score_mod,block_mask,enable_gqa)
    try:
        g['last']=gpu([ids.size(1)-1]*len(ids))
        net._proj_kv=wrap;g['_flex_attn_compiled']=hook
        forward(net,ids)
    finally:
        net._proj_kv=old;g['_flex_attn_compiled']=flex
    assert len(tokens)==10
    return c
def expand(n,store,mode,bases,table):
    cache=dict(store)
    if mode in ['table','writerTable']:
        ids=store['id'].squeeze(-1)
        cache['v0']=heads(F.embedding(ids,table))
    if mode=='solve':
        cache['f7']=structural(n,cache['k4'],cache['k7'],cache['v0'],cache['f4'],bases)['pred']
    if mode in ['writer','writerTable']:
        k4,v4,b=proj(n,store['x4'],4)
        k7,v7,a=proj(n,store['x7'],7)
        pred=fused(cache['v0'],v4,v7,cache['f4'],b,a)[0]
        cache.update(k4=k4,k7=k7,f7=pred)
    return cache
def step(n,ids,store,tick,mode,bases,table):
    # there is no reference to any past input outside this cache, and no future positions
    prev=expand(n,store,mode,bases,table)
    current={'id':ids[...,None].int()}
    c=n.cos[:,:,tick:tick+1];s=n.sin[:,:,tick:tick+1]
    x=n.emb(ids);src=[unit_rms(x)];raw=[]
    for t in range(10):
        j=n.body_layer_map[t-1] if t else -1
        h=x if t==0 else x+n.tokmix_alpha_attn[t]*n.tok_mixer_attn(t,src)
        z=n.n1[t](h)
        q=n._proj_q(z,c,s,n.body_wq[j] if t else n.attn0_wq,t,j)
        if t==0 or t in n.ref_set:
            k,v=n._proj_kv(z,c,s,n.body_wk[j] if t else n.attn0_wk,n.body_wv[j] if t else n.attn0_wv,t,j)
            raw.append(v);current['k'+str(t)]=k
            if t in [4,7]:current['x'+str(t)]=z
            key=torch.cat([prev['k'+str(t)],k],2)
            if not t:
                current['v0']=v
                v0=torch.cat([prev['v0'],v],2)
            else:
                gate=n.slot_gates[len(raw)-2](z).reshape(len(ids),1,4,len(raw)).softmax(-1).transpose(1,2)
                val=sum(gate[...,i:i+1]*item for i,item in enumerate(raw))
                current['f'+str(t)]=val
                vf=torch.cat([prev['f'+str(t)],val],2)
        W=n.swa_window if t in n.swa_loops else tick+1
        K=key[:,:,-W:]
        if t:
            V=torch.cat([v0[:,:,-W:],vf[:,:,-W:]],-1)
        else:V=v0[:,:,-W:]
        assert K.size(2)==V.size(2)==min(tick+1,W)
        m=torch.ones((1,K.size(2)),device=x.device,dtype=torch.bool)
        y=(native_sdpa if t else softcap_sdpa)(q,K,V,m)
        if t:
            yy,ff=y.chunk(2,-1)
            g=n.q_gates[t-1](z).sigmoid().transpose(1,2)[...,None]
            o=(n.yn_raw(yy)*g).transpose(1,2).flatten(-2)
            f=(n.yn_src(ff)*(1-g)).transpose(1,2).flatten(-2)
            x=x+n.body_wo[j](o*n.raw_scale[t-1]+n.og_body[j](z)*f)
        else:
            x=x+n.attn0_wo(n.yn_src(y).transpose(1,2).flatten(-2)*n.og_l0(z))
        h=x if t==0 else x+n.tokmix_alpha_ffn[t]*n.tok_mixer_ffn(t,src)
        x=x+n.ffn(n.n2[t](h),t,n.shared_stage_map[t])
        src.append(unit_rms(x))
    # Return only the intended tensors. No histories survive successive calls.
    new={}
    for k in names(mode):
        old=store[k]
        if k in SMALL:old=old[...,-255:,:]
        new[k]=torch.cat([old,current[k]],-2).contiguous()
    return n.head(n.nf(x))[:,0],new
def run(n,f,case,tag,bases,table,bs,L):
    print(case,tag,bs,L,flush=True)
    x=gpu(getdata(tag)[:bs]);T=x.size(1)-1;start=T-L
    first=prefill(n,f,x[:,:start])
    outp=out/f'{case}_stream_{tag}.npz'
    results=[];raw={}
    stores={mode:prune(first,mode) for mode in ['native','solve','writer','table','writerTable']}
    del first
    gold=np.load(out/f'{case}_live_{tag}.npz')
    for mode in list(stores):
        cache=stores.pop(mode)
        bytes_used(cache,mode,bs,start)
        tt=table if 'table' in mode.lower() else None
        sol=bases if mode=='solve' else None
        torch.cuda.synchronize()
        t0=perf_counter();nlls=[];winners=[]
        for t in range(start,T):
            logits,cache=step(n,x[:,t:t+1].clone(),cache,t,mode,sol,tt)
            ce=nll(logits,x[:,t+1])
            winners.append(logits.argmax(-1));nlls.append(ce)
            used=bytes_used(cache,mode,bs,t+1)
        torch.cuda.synchronize()
        dt=perf_counter()-t0
        a=torch.stack(nlls,1).cpu().numpy();b=torch.stack(winners,1).cpu().numpy()
        raw[mode]=a;raw['top_'+mode]=b
        cand={'native':'truth','table':'truth','writerTable':'writer'}.get(mode,mode)
        err=a-gold['nll_'+cand][:bs,-L:];flips=(b!=gold['top_'+cand][:bs,-L:])
        result=dict(case=case,tag=tag,mode=mode,batch=bs,prompt=start,T=T,targets=bs*L,
                    cache_bytes=used,bytes_each=used//bs,shared_table=tt.numel()*tt.element_size() if tt is not None else 0,
                    solver_bytes=sum(x[k].untyped_storage().nbytes() for x in sol.values() for k in ['left','null','ig','kg']) if sol else 0,
                    seconds=round(dt,3),nll_mae=float(np.abs(err).mean()),nll_max=float(np.abs(err).max()),top_mismatch=int(flips.sum()),
                    vs_native=float((a-raw['native']).mean()))
        results.append(result);print(result,flush=True)
        del cache
    save(outp,raw)
    dump(f'{case}_stream_{tag}.csv',results)
    assert all(r['nll_mae']<.001 for r in results)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case);assert n.order==0
        bases={t:decode_init(n,t) for t in (4,7)}
        table=n.attn0_wv(n.n1[0](n.emb.weight))
        assert table.shape==(50304,512)
        for tag in sys.argv[2:]:
            b,L={'pilot':(2,3),'fresh':(16,32),'maxctx':(8,8)}[tag]
            run(n,f,case,tag,bases,table,b,L)

