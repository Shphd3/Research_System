"""Frozen last-token counterfactual replay. Each column edits exactly one layer."""
from pathlib import Path
import argparse, json, sys, time, datetime
import numpy as np
import torch
import torch.nn.functional as F
from stories import MODEL, STYLES, sha, save
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'1210_frozen_context_kv'))
from native import load_model, NativeForward

def t(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.long)
def expand(x):
    return x.repeat_interleave(2,dim=1)
def attend(q,k,v):
    s=(q.unsqueeze(-2)@k.transpose(-2,-1)).squeeze(-2)*(128**-.5)
    a=s.softmax(-1)
    return a,(a.unsqueeze(-2)@v).squeeze(-2)
def col(x,i):
    return x[torch.arange(len(i),device=i.device),:,i]
def replace(x,y,i,j):
    x=x.clone()
    b=torch.arange(len(i),device=i.device)
    for z in (i,j):
        x[b,:,z]=y[b,:,z]
    return x
def pair(a,ap,v,i,j):
    w=col(a,i)+col(a,j)
    other=col(ap,i)+col(ap,j)
    r=col(a,i)/w
    rp=col(ap,i)/other
    delta=(w*(rp-r)).unsqueeze(-1)*(col(v,i)-col(v,j))
    err=torch.stack([((w*rp+w*(1-rp))-w).abs().max(),
                     (w*(col(a,i)/w-r)).abs().max()])
    return delta,torch.stack([w,r,rp],-1),err
def swap_head(z,vec,i):
    z=z.clone()
    z[:,i]=vec
    return z

def last(block,impl,h,rd,l,idx):
    """All pre-existing branches retain the native *prefix*, not the last KV."""
    b,p,_=h.shape
    a=block.self_attn
    x=block.input_layernorm(h)
    q=a.q_norm(a.q_proj(x).view(b,p,16,128)).transpose(1,2)
    k=a.k_norm(a.k_proj(x).view(b,p,8,128)).transpose(1,2)
    v=a.v_proj(x).view(b,p,8,128).transpose(1,2)
    q,k=impl.apply_rotary_pos_emb(q,k,*(part[:,-1:] if part.shape[0]==1 else part[idx,-1:] for part in rd.rope))
    _,K,V=rd.qkv[l]
    s=torch.cat([q@expand(K[idx,:,:-1]).transpose(-2,-1),
                 (q*expand(k)).sum(-1,keepdim=True)],-1)*a.scaling
    prob=s.softmax(-1)
    return (prob[...,:-1]@expand(V[idx,:,:-1])+prob[...,-1:]*expand(v)).transpose(1,2)

def design(rows,style):
    n=len(rows)
    nq=len(rows[0]['gold'][style])
    versions=len(rows[0]['ids'][style])
    ids=t([x['ids'][style] for x in rows]).flatten(0,1)
    group=torch.arange(n,device='cuda').repeat_interleave(nq)
    j=torch.arange(nq,device='cuda').repeat(n)
    src=group*versions+j
    gold=t([x['gold'][style] for x in rows]).flatten()
    cid=t([x['cids'] for x in rows])[group]
    pos=t(rows[0]['where'])
    roles={}
    for role in (['item','person'] if style=='direct' else [style]):
        flip=2 if role=='person' else 1
        other=1 if role=='person' else 2
        alt=gold.view(n,nq)[group,j^flip]
        i,k,u,v=[pos[x] for x in (gold,alt,gold^other,alt^other)]
        sources={}
        if role=='item':
            for name,offset in [('name',4),('color',6)]:
                sources[name]=[(group*versions+offset+owner,i0,k0)
                               for owner,i0,k0 in ((gold//2,i,k),(1-gold//2,u,v))]
        if role=='person':
            sources['person']=[(group*versions+8,i,k),(group*versions+8,u,v)]
        roles[role]=(group*versions+(j^flip),i,k,u,v,alt,sources)
    return ids,src,gold,cid,roles

def new_branches(rd,l,src,roles):
    Q,K,V=rd.qkv[l]
    q=Q[src,:,-1]
    k,v=expand(K[src]),expand(V[src])
    a,z=attend(q,k,v)
    ops={'noop':z}
    physics={}
    errors=[]
    for role,(don,i,j,u,w,_,sources) in roles.items():
        name=role+'/'
        qd=Q[don,:,-1]
        ad,zd=attend(qd,k,v)
        d,info,err=pair(a,ad,v,i,j)
        du,ui,er2=pair(a,ad,v,u,w)
        errors.extend([err,er2])
        physics[role]=torch.cat([info,ui,d.norm(dim=-1,keepdim=True),du.norm(dim=-1,keepdim=True)],-1)
        if role=='rule':
            for x in (K,V):
                for pos in (i,j,u,w):
                    err_kv=(col(x[src],pos)-col(x[don],pos)).abs().max()
                    errors.append(torch.stack([err_kv,err_kv]))
        ops[name+'Q']=zd
        ops[name+'Q04']=swap_head(z,zd[:,4],4)
        ops[name+'Pall']=z+d
        ops[name+'Uall']=z+du
        ops[name+'U04']=swap_head(z,z[:,4]+du[:,4],4)
        ops[name+'twin']=swap_head(z,z[:,5]+d[:,4],5)
        for h in (range(16) if role=='item' else [4]):
            ops[name+f'P{h:02}']=swap_head(z,z[:,h]+d[:,h],h)
        for kind,pairs in sources.items():
            for suffix,(donor,x,y) in zip(('','_other'),pairs):
                kt=replace(k,expand(K[donor]),x,y)
                vt=replace(v,expand(V[donor]),x,y)
                for op,kk,vv in [('K',kt,v),('V',k,vt),('KV',kt,vt)]:
                    ops[name+kind+'_'+op+suffix]=attend(q,kk,vv)[1]
    return ops,physics,torch.stack(errors).amax(0)

def score(model,states,cids):
    b,p,_=states.shape
    scores=[]
    tokens=[]
    ids=cids.unsqueeze(1).expand(b,p,4).reshape(-1,4)
    ok=[]
    for start,part in enumerate(states.flatten(0,1).split(512)):
        logits=model.lm_head(part)
        ok.append(logits.abs().amax())
        scores.append(logits.gather(1,ids[start*512:start*512+len(part)]))
        tokens.append(logits.argmax(1))
    assert torch.isfinite(torch.stack(ok)).all().item()
    return torch.cat(scores).view(b,p,4),torch.cat(tokens).view(b,p)

def score_err(a,b):
    # All pair margins, not just the labelled target/competitor.
    d=a-b
    return (d.max(-1).values-d.min(-1).values).amax().item()

def verify(model,impl,rd,ids,src,cid,roles,cols,scores):
    """Independent full-prefix SDPA forward with explicit row replacement at L19."""
    arms=[(r,x) for r in roles for x in ['Q','P04','twin','U04','Pall','Q04']]
    for r in roles:
        for kind in roles[r][-1]:
            arms.extend((r,kind+'_'+x) for x in ['K','V','KV','K_other'])
    class Whole(NativeForward):
        def attention(self,module,q,k,v,mask,**kwargs):
            out,aux=self.native(module,q,k,v,mask,**kwargs)
            if module.layer_idx!=19:return out,aux
            out=out.clone()
            qq,kk,vv=rd.qkv[19]
            def row(q,k,v):
                return F.scaled_dot_product_attention(q[:,:,-1:],expand(k),expand(v))[:,:,0]
            def probs(q,k):
                return torch.einsum('bhd,bhsd->bhs',q[:,:,-1],expand(k)).div(128**.5).softmax(-1)
            for z,(r,op) in enumerate(arms):
                sl=slice(z*len(src),(z+1)*len(src))
                qc,kc,vc=q[sl],k[sl],v[sl]
                donor,i,j,u,w,_,sources=roles[r]
                if op=='Q':
                    out[sl,-1]=row(qq[donor],kc,vc)
                elif op=='Q04':
                    out[sl,-1,4]=row(qq[donor],kc,vc)[:,4]
                elif op in ('P04','U04','twin','Pall'):
                    if op=='U04':i,j=u,w
                    a=probs(qc,kc);ad=probs(qq[donor],kc)
                    old=a.clone()
                    b=torch.arange(len(src),device='cuda')
                    scale=(a[b,:,i]+a[b,:,j])/(ad[b,:,i]+ad[b,:,j])
                    for pos in (i,j):a[b,:,pos]=ad[b,:,pos]*scale
                    if op=='twin':
                        out[sl,-1,5]+=torch.einsum('bs,bsd->bd',(a-old)[:,4],vc[:,2])
                    else:
                        rebuilt=torch.einsum('bhs,bhsd->bhd',a,expand(vc))
                        if op=='Pall':out[sl,-1]=rebuilt
                        else:out[sl,-1,4]=rebuilt[:,4]
                else:
                    kind,swap,*other=op.split('_')
                    donor,i,j=sources[kind][int(bool(other))]
                    b=torch.arange(len(src),device='cuda')
                    kc,vc=kc.clone(),vc.clone()
                    for pos in (i,j):
                        if 'K' in swap:kc[b,:,pos]=kk[donor,:,pos]
                        if 'V' in swap:vc[b,:,pos]=vv[donor,:,pos]
                    out[sl,-1]=row(qc,kc,vc)
            return out,aux
    with Whole(model,impl,capture_qkv=False) as whole:
        both=whole.forward(ids[src].repeat(len(arms),1))[:,-1]
    pred,_=score(model,both.reshape(len(arms),len(src),-1).transpose(0,1),cid)
    return {r+'/'+op:score_err(pred[:,z],scores[:,cols.index(f'19/{r}/{op}')])
            for z,(r,op) in enumerate(arms)}
def fact_checks(model,impl,ids,src,cid,roles):
    # Here change the *input* and keep the actual question for each receiver.
    batches=[]
    names=[]
    for role in roles:
        for kind,options in roles[role][-1].items():
            for suffix,(donor,_,_) in zip(('','_other'),options):
                batches.append(torch.cat([ids[donor,:36],ids[src,36:]],1))
                names.append(kind+suffix)
    with NativeForward(model,impl,capture_qkv=False) as check:
        h=check.forward(torch.cat(batches,0))[:,-1].view(len(batches),len(src),-1).transpose(0,1)
    sc,top=score(model,h,cid)
    return dict(fact_scores=sc,fact_top=top),names

def batch(model,impl,rows,style,small):
    ids,src,gold,cid,roles=design(rows,style)
    with NativeForward(model,impl,capture_hidden=True) as rd:
        states=rd.forward(ids)
    base,top=score(model,states[src,-1:],cid)
    cols=['unpatched']
    h=rd.hidden[0][src,-1:]
    metrics={r:[] for r in roles}
    errors=[]
    for l,block in enumerate(model.model.layers):
        z=last(block,impl,h,rd,l,src)
        ops,stats,err=new_branches(rd,l,src,roles)
        for r in roles:metrics[r].append(stats[r])
        errors.append(err)
        cols.extend(f'{l}/{op}' for op in ops)
        z=torch.cat([z,torch.stack(list(ops.values()),1)],1)
        residual=torch.cat([h,rd.hidden[l][src,-1:].expand(-1,len(ops),-1)],1)
        h=residual+block.self_attn.o_proj(z.flatten(2))
        h=h+block.mlp(block.post_attention_layernorm(h))
    sc,tok=score(model,model.model.norm(h),cid)
    err=score_err(sc[:,[0]+[cols.index(f'{l}/noop') for l in range(28)]],base)
    checks={'noop_max':err,'invariant_max':torch.stack(errors).amax().item()}
    if small:
        checks['ref']=verify(model,impl,rd,ids,src,cid,roles,cols,sc)
    data={'scores':sc,'top':tok,'base':base[:,0],'base_top':top[:,0],'gold':gold,'cids':cid}
    for role in roles:
        data['obs_'+role]=torch.stack(metrics[role],1)
        data['competitor_'+role]=roles[role][-2]
    names=[]
    if style=='direct':
        facts,names=fact_checks(model,impl,ids,src,cid,roles)
        data.update(facts)
    arrays={k:v.cpu().numpy() for k,v in data.items()}
    assert all(np.isfinite(a).all() for a in arrays.values())
    assert checks['noop_max']<=.005 and checks['invariant_max']<1e-5 and max(checks.get('ref',{'':0}).values())<=.005,checks
    return arrays,dict(columns=cols,facts=names,roles=list(roles),obs=['mass','ratio','donor_ratio','other_mass','other_ratio','other_donor_ratio','delta_norm','other_delta_norm']),checks

@torch.inference_mode()
def main(root,split,out):
    start=time.time()
    out.mkdir(exist_ok=False)
    assert split in ('smoke','example','full')
    if split=='full':
        for prev in ('smoke','example'):
            assert json.loads((root/prev/'receipt.json').read_text())['complete']
    source=root/'inputs'/(split+'.jsonl')
    meta=json.loads((root/'inputs/manifest.json').read_text())
    assert sha(source)==meta['files'][source.name]
    rows=[json.loads(line) for line in source.read_text().splitlines()]
    assert len(rows)==meta['counts'][split]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    model,impl=load_model(MODEL)
    model=model.float()
    assert len(model.model.layers)==28 and not any(p.requires_grad for p in model.parameters())
    import transformers
    receipt=dict(start=datetime.datetime.now(datetime.timezone.utc).isoformat(),split=split,
                 torch=torch.__version__,transformers=transformers.__version__,
                 gpu=torch.cuda.get_device_name(),gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
                 input_sha=sha(source),run_sha=sha(__file__),samples=len(rows),checks=[],files={})
    print(receipt,flush=True)
    for style in STYLES:
        step=4 if style=='direct' else 8
        for startrow in range(0,len(rows),step):
            group=rows[startrow:startrow+step]
            arr,info,chk=batch(model,impl,group,style,split!='full')
            arr['family']=np.array([x['family'] for x in group])
            if startrow==0:
                save(out/(style+'.json'),info)
                previous=info
            else:assert previous==info
            file=out/f'{style}_{startrow:04}.npz'
            np.savez(file,**arr)
            receipt['files'][file.name]=sha(file)
            checked=dict(batch=file.name,seconds=round(time.time()-start,2),peak_gb=round(torch.cuda.max_memory_allocated()/1e9,3),**chk)
            print(json.dumps(checked),flush=True)
            receipt['checks'].append(checked)
    receipt.update(complete=True,seconds=time.time()-start)
    save(out/'receipt.json',receipt)
    print('COMPLETE',split,receipt['seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path);a.add_argument('split');a.add_argument('out',type=Path)
    main(**vars(a.parse_args()))
