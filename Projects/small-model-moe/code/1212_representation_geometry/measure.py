"""Read native tensors only. No parameter update, fitted readout or attention substitution."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from inputs import BASE, SEED, sha, dump

CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE.parent/'1210_frozen_context_kv'))
from native import NativeForward,load_model
TAGS=('H','Kpre','K','V','dH')

def arrays(reader,l):
    h=reader.hidden[l+1].float()
    return dict(H=h.unsqueeze(2),Kpre=reader.pre_keys[l].transpose(1,2).float(),
                K=reader.qkv[l][1].transpose(1,2).float(), V=reader.qkv[l][2].transpose(1,2).float(),
                dH=(h-reader.hidden[l].float()).unsqueeze(2))

def saved(x):
    return x.detach().cpu().numpy()

def cuda(x):
    return torch.as_tensor(x,dtype=torch.long,device='cuda')

def batch(rows,pad=151643):
    n=max(len(r['ids']) for r in rows)
    return cuda([r['ids']+[pad]*(n-len(r['ids'])) for r in rows])

def save_short(path,x):
    # Keep the selected native features on disk alongside the numerical outputs.
    # Analyses themselves use FP32 tensors, before this optional storage conversion.
    y=x.half()
    if not torch.isfinite(y).all().item():
        y=x.float()
    np.save(path,saved(y))

def kernel(X):
    # X = [block, aligned observations, features].
    X=X.float()-X.float().mean(1,keepdim=True)
    gram=X@X.transpose(1,2)
    vec=F.normalize(gram.flatten(1),dim=1)
    return vec

def cka_check(raw):
    n=raw.size(1)
    X=raw.flatten(1,2)
    G=kernel(X)
    out={'raw':saved(G@G.T)}
    for i in [0,1]:
        g=kernel(raw[:,i::2].flatten(1,2))
        out['split'+str(i)]=saved(g@g.T)
    # Shuffle whole records, keeping all 8 within-record slots in their original order.
    rng=np.random.default_rng(SEED+11)
    for i in range(4):
        perm=cuda(rng.permutation(n))
        remap=(perm[:,None]*8+torch.arange(8,device='cuda')).flatten()
        sh=G.view(28,n*8,n*8).index_select(1,remap).index_select(2,remap).flatten(1)
        out['null'+str(i)]=saved(G@sh.T)
        del sh
    return out

def natural(reader,docs,out):
    sampled={k:[] for k in TAGS}
    cosines={k:[] for k in TAGS}
    for i in range(0,len(docs),16):
        rows=docs[i:i+16]; n=len(rows)
        reader.forward(batch(rows))
        ix=cuda([r['cka'] for r in rows])
        nz=cuda([len(r['triples']) for r in rows])
        triples=cuda([r['triples']+[[[0,0]]*3]*(24-len(r['triples'])) for r in rows])
        valid=(torch.arange(24,device='cuda')[None,:]<nz[:,None]).float()
        idx=torch.arange(n,device='cuda')
        feats={k:[] for k in TAGS}; values={k:[] for k in TAGS}
        for l in range(28):
            for k,x in arrays(reader,l).items():
                feats[k].append(x[idx[:,None],ix].flatten(2))
                pts=F.normalize(x[idx[:,None,None,None],triples],dim=-1)
                c=(pts[:,:,:,0]*pts[:,:,:,1]).sum(-1)
                c=(c*valid[:,:,None,None]).sum(1)/nz[:,None,None]
                values[k].append(c)
        for k in TAGS:
            sampled[k].append(torch.stack(feats[k]))
            cosines[k].append(torch.stack(values[k]))
        if i%128==0: print('natural',i+n,flush=True)
    results={}; cosine={}
    for k in TAGS:
        x=torch.cat(sampled.pop(k),dim=1).contiguous()
        save_short(out/f'positions_{k}.npy',x)
        cosine[k]=saved(torch.cat(cosines[k],dim=1))
        for condition,v in cka_check(x).items():
            results[k+'_'+condition]=v
        print('CKA',k,tuple(x.shape),flush=True)
    np.savez(out/'cka.npz',**results)
    np.savez(out/'matched.npz',**cosine)

def stories(reader,model,rows,out):
    scores=[]; opens=[]; logits=[]; last={k:[] for k in TAGS}
    for i in range(0,len(rows),32):
        rr=rows[i:i+32]
        ids=batch(rr)
        ix=torch.arange(len(rr),device='cuda')
        end=cuda([len(r['ids'])-1 for r in rr])
        pos=cuda([r['positions'] for r in rr])
        states=reader.forward(ids)
        y=model.lm_head(states[ix,end]).float()
        opens.append(saved(y.argmax(-1)))
        logits.append(saved(y.gather(-1,cuda([r['cids'] for r in rr]))))
        features={k:[] for k in TAGS}; qk=[]; fixed={k:[] for k in TAGS}
        for l in range(28):
            for k,x in arrays(reader,l).items():
                features[k].append(x[ix,end])
                if not i: fixed[k].append(x[:4,:len(rr[0]['ids'])])
            q,keys,_=reader.qkv[l]
            q=q.transpose(1,2)[ix,end].float()
            targets=keys.transpose(1,2)[ix[:,None],pos].float().repeat_interleave(2,dim=2)
            qk.append(torch.einsum('bhd,bthd->bht',q,targets)*(128**-.5))
        scores.append(saved(torch.stack(qk,1)))
        for k in TAGS:
            last[k].append(torch.stack(features[k],1))
        if not i:
            exemplar={k:saved(torch.stack(t,1)) for k,t in fixed.items()}
            np.savez(out/'fixed_story.npz',**exemplar)
        if i%1024==0:print('stories',i+len(rr),flush=True)
    # Each four consecutive rows have the same question with flip = 0,1,2,3.
    # Across the four comparisons, each slot of the 2x2 design is used symmetrically.
    changes={}
    for k in TAGS:
        feat=torch.cat(last.pop(k)).contiguous()
        save_short(out/f'query_{k}.npy',feat)
        z=F.normalize(feat,dim=-1)
        delta=[]
        for j in [1,2]:
            # half squared distance = one minus cosine for unit vectors; stable near zero
            alt=torch.arange(len(rows),device='cuda')^j
            delta.append(.5*(z-z[alt]).square().sum(-1).mean(-1))
        changes[k]=saved(torch.stack(delta,1))
    np.savez(out/'stories.npz',logits=np.concatenate(logits),top=np.concatenate(opens),
             qk=np.concatenate(scores),**changes)

@torch.inference_mode()
def run(args):
    start=time.monotonic()
    out=args.output;out.mkdir(exist_ok=False)
    import transformers
    meta=json.loads((args.inputs/'manifest.json').read_text())
    docs,prompts=([json.loads(s) for s in (args.inputs/f'{key}.jsonl').read_text().splitlines()]
                  for key in ['natural','stories'])
    for k in ('natural.jsonl','stories.jsonl'):
        assert sha(args.inputs/k)==meta['sha256'][k]
    if args.smoke:docs=docs[:8];prompts=prompts[:32]
    torch.backends.cuda.matmul.allow_tf32=False
    model,impl=load_model(BASE)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert (model.config.num_hidden_layers,model.config.num_attention_heads,model.config.num_key_value_heads)==(28,16,8)
    ids=batch(prompts[:4])
    raw=model.model(input_ids=ids,use_cache=False).last_hidden_state.float()
    with NativeForward(model,impl,capture_hidden=True,capture_qkv=True) as reader:
        x=reader.forward(ids).float()
        replay=(x-raw).abs().max().item()
        prefix=(x[0,:prompts[0]['positions'][0]]-x[1,:prompts[0]['positions'][0]]).abs().max().item()
        assert replay==0 and prefix==0 and reader.patch is None and len(reader.qkv)==28
        print('native passthrough, causal prefix max diff',replay,prefix,flush=True)
        natural(reader,docs,out)
        stories(reader,model,prompts,out)
        assert reader.patch is None
    for f in ['cka','matched','stories','fixed_story']:
        with np.load(out/f'{f}.npz') as data:
            for v in data.values():assert np.isfinite(v).all(),f
    receipt=dict(seconds=time.monotonic()-start,model=str(BASE),model_sha256=meta['sha256']['model.safetensors'],
                 tokenizer_sha256=meta['sha256']['tokenizer.json'],device=torch.cuda.get_device_name(),
                 native_max_abs_error=replay,identical_prefix_error=prefix,torch=torch.__version__,
                 transformers=transformers.__version__,dtype=str(model.dtype),smoke=args.smoke,
                 n_prompts=len(prompts),n_docs=len(docs),n_targets=len(prompts),peak_bytes=torch.cuda.max_memory_allocated(),
                 n_params_grad=sum(p.numel() for p in model.parameters() if p.requires_grad),interventions=0,
                 input_manifest=sha(args.inputs/'manifest.json'),
                 code_sha256={str(p):sha(p) for p in [Path(__file__),CODE.parent/'1210_frozen_context_kv/native.py']})
    dump(out/'receipt.json',receipt);print(receipt)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('inputs',type=Path);ap.add_argument('output',type=Path)
    ap.add_argument('--smoke',action='store_true')
    run(ap.parse_args())
