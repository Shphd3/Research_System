"""E03. Frozen final-query value interventions. No changes to prefix or parameters."""
import argparse, datetime, json, os, sys, time, platform
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent/'1213_qkv_interchange'))
from run import last, expand, NativeForward, load_model, MODEL, sha, save

LAYERS = [3, 13, 23]
READ = ['P','S','X4','X5','midS','midX4','midX5'] + [f'R{k}' for k in range(9)]
SOURCES = ['base','related','unrelated']
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def gpu(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.long)

def inputs(root):
    base = root/'inputs'
    man = json.loads((base/'manifest.json').read_text())
    for name in ['stories.jsonl','model.safetensors','tokenizer.json','config.json']:
        assert sha((base if name=='stories.jsonl' else MODEL)/name)==man['sha256'][name], name
    assert man['sha256']['stories.jsonl']=='3d14f1b1138ddeee2461af496199b9d5d1a1b3f827b267771c77e6911de1ea7a'
    rows = [json.loads(s) for s in (base/'stories.jsonl').read_text().splitlines()]
    table = {(x['family'],x['style'],x['query'],x['flip']):x for x in rows}
    assert len(rows)==len(table)==4128
    groups=defaultdict(list)
    for fid in range(-1,128):
        for style in ['name','use']:
            for q in range(4):
                group=[table[fid,style,q,k] for k in range(4)]
                for t,x in enumerate(group):
                    assert x['positions']==[6,15,24,33] and x['question']==36
                    assert x['ids'][x['positions'][q]]==x['cids'][x['answer']]
                    assert len(set(x['cids']))==4
                    for j in [0,1]:
                        y=group[t^(1<<j)]
                        assert x['cids']==y['cids'] and len(x['ids'])==len(y['ids'])
                        assert (x['answer']!=y['answer'])==(q%2==j)
                        assert [i for i,(u,v) in enumerate(zip(x['ids'],y['ids'])) if u!=v]==[6+9*j,24+9*j]
                groups[style,len(group[0]['ids']),fid==-1].append(group)
    return groups

def plan(rows):
    q=np.array([x['query'] for x in rows])
    t=np.array([x['flip'] for x in rows])
    assert np.array_equal(t,np.arange(len(rows))%4)
    donors=np.stack([np.arange(len(rows)),np.arange(len(rows))^(1<<(q%2)),
                     np.arange(len(rows))^(1<<(1-q%2))],1)
    which=np.arange(36)//9%2==q[:,None]%2
    mask=np.stack([np.zeros_like(which),which,~which],1)
    rand=[]
    for x in rows:
        rng=np.random.Generator(np.random.PCG64(1213202630+x['family']))
        rand.append(np.array([rng.permutation(9)+9*j for j in range(4)]).T)
    return gpu(donors),gpu(mask).bool(),gpu(np.array(rand))

def branches(rd,layer,donors,mask,rand):
    Q,K,V=rd.qkv[layer]
    q=Q[:,:,-1].contiguous()
    k=expand(K)
    a=(q.unsqueeze(2)@k.transpose(2,3)).squeeze(2).mul(128**-.5).softmax(-1)
    native=V[:,:,:36]
    b=len(V)
    raw=torch.where(mask[:,:,None,:,None],native[donors],native[:,None])
    # Shared weights for all conditions. Preserve the full original question contribution.
    value0=(a.unsqueeze(-2)@expand(V)).squeeze(-2)
    logits0=(q.unsqueeze(2)@k.transpose(2,3)).squeeze(2)
    q0,k0=q.clone(),K.clone()
    zlist=[]; evidence=defaultdict(list)
    recon=[]
    for mode in READ:
        if mode=='P':
            h=raw
        elif mode.startswith('R'):
            ix=rand[:,int(mode[1:])].repeat_interleave(9,1)
            h=raw.gather(3,ix[:,None,None,:,None].expand(-1,3,8,-1,128))
        else:
            r=int(mode[-1]) if 'X' in mode else 0
            h=raw.roll(-r,3).unflatten(3,(4,9)).mean(4).repeat_interleave(9,3).roll(r,3)
            if mode.startswith('mid'):
                h[:,:,:,:9]=native[:,None,:,:9]
                h[:,:,:,27:]=native[:,None,:,27:]
        diff=h-native[:,None]
        magnitude=diff.norm(dim=-1)
        active=(magnitude>0).any(2)
        if mode=='P':
            allowed=mask
        elif mode.startswith('mid'):
            allowed=torch.zeros_like(mask)
            allowed[:,:,9:27]=True
        else:
            allowed=torch.ones_like(mask)
        recon.append((active & ~allowed).any())
        # GQA pairs attend with distinct weights but share a V.
        dz=(a[:,:,:36].reshape(b,1,8,2,36)@diff).flatten(2,3)
        zlist.append(value0[:,None]+dz)
        evidence['change_bits'].append(((magnitude>0).long()*(1<<torch.arange(8,device='cuda'))[None,None,:,None]).sum(2).byte())
        evidence['position_norm'].append(magnitude.norm(dim=2))
        evidence['value_norm'].append(magnitude.norm(dim=-1))
        evidence['weight_on_target'].append((allowed[:,:,None]*a[:,None,:,:36]).sum(-1))
        evidence['weight_on_change'].append((active[:,:,None]*a[:,None,:,:36]).sum(-1))
        evidence['output_norm'].append(dz.norm(dim=-1))
    assert not torch.stack(recon).any().item()
    assert torch.equal(q,q0) and torch.equal(K,k0)
    anew=(Q[:,:,-1].contiguous().unsqueeze(2)@expand(K).transpose(2,3)).squeeze(2).mul(128**-.5).softmax(-1)
    att_err=(anew-a).abs().max().item()
    assert att_err<=1e-6
    stats={k:torch.stack(v,1) for k,v in evidence.items()}
    stats['attention']=a[:,:,:36]
    stats['qk_max'] = logits0.abs().amax((1,2))
    # Cosines for native history, retaining all positions for distance matching.
    unit=F.normalize(native,dim=-1)
    stats['cosines']=(unit@unit.transpose(-1,-2)).mean(1)
    return torch.stack(zlist,1).flatten(1,2),stats,att_err

def score(model,states,cid,ans):
    b,n,d=states.shape
    colors=cid[:,None].expand(-1,n,-1).reshape(-1,4)
    y=ans[:,None].expand(-1,n).flatten()
    result=[]
    for i,h in enumerate(states.reshape(-1,d).split(384)):
        sl=slice(i*384,(i+1)*384)
        z=model.lm_head(h)
        v=z.gather(1,colors[sl])
        high,tok=z.topk(2,dim=-1)
        ce=z.logsumexp(1)-v.gather(1,y[sl,None]).squeeze(1)
        result.append(torch.cat([v,ce[:,None],tok[:,:1].float(),high[:,0:1]-high[:,1:2]],1))
    out=torch.cat(result).reshape(b,n,-1)
    assert torch.isfinite(out).all().item()
    return out

def errors(x,y):
    dif=x-y
    return [float((dif[...,:4].amax(-1)-dif[...,:4].amin(-1)).max()),float(dif[...,4].abs().max()),
            int((x[...,5]!=y[...,5]).sum())]

def full_reference(model,impl,ids,cids,ans,layer,donors,mask,rand):
    """Independent forward; recompute all tokens. Explicit sets instead of roll/reshape/deltas."""
    n=len(ids)
    class Direct(NativeForward):
        def attention(self,module,q,k,v,attention_mask,**kwargs):
            out,aux=self.native(module,q,k,v,attention_mask,**kwargs)
            if module.layer_idx!=layer:
                return out,aux
            out=out.clone()
            for j,(mode,source) in enumerate(self.arms):
                s=slice(n*j,n*(j+1))
                val=v[s].clone()
                for row in range(n):
                    obj=int(self.qids[row]%2)
                    take=(obj if source==1 else 1-obj)
                    if source:
                        other=row^(1<<take)
                        for start in [take*9,take*9+18]:
                            val[row,:,start:start+9]=v[s][other,:,start:start+9]
                # The interior check masks the donor as well as the averaging operation.
                work=v[s].clone() if mode.startswith('mid') else val.clone()
                if mode!='P':
                    offset=int(mode[-1]) if 'X' in mode else 0
                    for g in range(4):
                        pos=[(offset+g*9+i)%36 for i in range(9)]
                        write=[t for t in pos if not mode.startswith('mid') or 9<=t<27]
                        if not write: continue
                        if mode.startswith('R'):
                            rr=rand[:,int(mode[1:]),g]
                            rep=val[torch.arange(n,device='cuda'),:,rr].unsqueeze(2)
                        else:
                            rep=val[:,:,pos].mean(2,keepdim=True)
                        work[:,:,write]=rep
                assert torch.equal(work[:,:,36:],v[s][:,:,36:])
                if mode.startswith('mid'):
                    assert torch.equal(work[:,:,:9],v[s][:,:,:9])
                    assert torch.equal(work[:,:,27:],v[s][:,:,27:])
                out[s,-1]=F.scaled_dot_product_attention(q[s,:,-1:],expand(k[s]),expand(work))[:,:,0]
            return out,aux
    result=[]
    arms=[(x,j) for x in READ for j in range(3)]
    with Direct(model,impl,capture_qkv=False) as ref:
        ref.qids=mask[:,1,9].cpu().numpy().astype(int)
        for i in range(0,len(arms),6):
            ref.arms=arms[i:i+6]
            h=ref.forward(ids.repeat(len(ref.arms),1))[:,-1].view(-1,n,1024).transpose(0,1)
            result.append(score(model,h,cids,ans))
    return torch.cat(result,1)

def batch(model,impl,rows,check):
    ids=gpu([x['ids'] for x in rows]); cid=gpu([x['cids'] for x in rows])
    ans=gpu([x['answer'] for x in rows]); idx=torch.arange(len(ids),device='cuda')
    donors,mask,rand=plan(rows)
    with NativeForward(model,impl,capture_hidden=True) as rd:
        states=rd.forward(ids)
    base=score(model,states[:,-1:],cid,ans)
    h=None
    report={}; fields=defaultdict(list)
    for l in range(LAYERS[0],len(model.model.layers)):
        block=model.model.layers[l]
        if h is not None:
            z=last(block,impl,h,rd,l,idx)
        if l in LAYERS:
            new,stats,e=branches(rd,l,donors,mask,rand)
            report[f'L{l}_attention']=e
            for name,val in stats.items():fields[name].append(val)
            add=rd.hidden[l][:,-1:].expand(-1,new.shape[1],-1)
            if h is None: h,z=add,new
            else: h,z=torch.cat((h,add),1),torch.cat((z,new),1)
        h=h+block.self_attn.o_proj(z.flatten(2))
        h=h+block.mlp(block.post_attention_layernorm(h))
    result=score(model,model.model.norm(h),cid,ans).reshape(len(ids),3,len(READ),3,7)
    report['noop']=errors(result[:,:,0,0],base)
    if check:
        for i,l in enumerate(LAYERS):
            ref=full_reference(model,impl,ids,cid,ans,l,donors,mask,rand)
            report[f'L{l}_ref']=errors(result[:,i].flatten(1,2),ref)
    data={k:torch.stack(v,1).cpu().numpy() for k,v in fields.items()}
    data.update(scores=result.cpu().numpy(),native=base[:,0].cpu().numpy(),rand=rand.cpu().numpy(),
                source_mask=mask.cpu().numpy(),ids=ids.cpu().numpy(),cids=cid.cpu().numpy(),answer=ans.cpu().numpy(),
                keys=np.array([[x['family'],int(x['style']=='use'),x['query'],x['flip']] for x in rows]))
    assert all(np.isfinite(v).all() for v in data.values())
    return data,report

@torch.inference_mode()
def main(root,stage):
    start=time.monotonic()
    dest=root/stage
    dest.mkdir(exist_ok=False)
    if stage=='full':
        test=json.loads((root/'smoke'/'receipt.json').read_text())
        assert test['complete'] and test['source_sha']==sha(__file__)
    groups=inputs(root)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    model,impl=load_model(MODEL)
    model=model.float()
    assert not any(x.requires_grad for x in model.parameters())
    assert model.config.hidden_size==1024 and model.config.num_hidden_layers==28
    import transformers
    receipt=dict(start=now(),stage=stage,complete=False,source_sha=sha(__file__),device=torch.cuda.get_device_name(),
        python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,
        layers=LAYERS,read=READ,sources=SOURCES,metrics=['z0','z1','z2','z3','ce','top','gap'],
        keys=['family','use','query','flip'],shards=[],rows=0)
    save(dest/'receipt.json',receipt)
    check=stage=='smoke'
    for (style,length,fixed),packed in sorted(groups.items()):
        if fixed!=check: continue
        for k in range(0,len(packed),8):
            rows=sum(packed[k:k+8],[])
            data,report=batch(model,impl,rows,check)
            name=f'{style}_{length}_{k:04}.npz'
            np.savez(dest/name,**data)
            receipt['shards'].append(dict(name=name,n=len(rows),check=report,sha256=sha(dest/name)))
            receipt['rows']+=len(rows)
            save(dest/'receipt.json',receipt)
            if check or k%64==0:
                print(now(),name,receipt['rows'],report,round(time.monotonic()-start,2),flush=True)
            assert report['noop'][2]==0, report
            for key,v in report.items():
                if isinstance(v,list):
                    assert v[0]<=.005 and v[1]<=.005,report
            assert time.monotonic()-start<7200
    assert receipt['rows']==(32 if check else 4096)
    receipt.update(end=now(),elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),complete=True)
    save(dest/'receipt.json',receipt)
    print('Complete',stage,receipt['rows'],receipt['elapsed'],receipt['peak'])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['smoke','full'],required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    main(args.out,args.stage)
