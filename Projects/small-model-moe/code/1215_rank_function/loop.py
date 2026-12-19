"""Frozen one-head ablations. Run under run.sh with existing loop checkpoint registry."""
import os,sys,math,time,json,hashlib
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'1205_looped_layer_exp1'))
from experiment1 import Config,LoopedTransformer,TokenSequences,build_attention_mask,document_ids_and_positions
from probe_qkv_parameter_spectrum import make_panel,token_nll,CONTEXT,sha
from score_qkv_parameter_spectrum import Evaluation
R=Path('/data/250010109/MoE_Router/experiments')
OLD=R/'1205_looped_layer_exp1'
RUN=R/'1215_rank_function'
replay=OLD/'artifacts/pairwise_review_20261207'
models={4:(51000,'paired_r4_finish/final.pt'),3:(51000,'fixed_r3_parallel/final.pt'),1:(30000,'fixed_r1_parallel/final.pt')}
def panel(alt):
    with np.load(replay/'teacher_frequency_annotations.npz') as f:
        al=f['aligned']
        idx,pos=make_panel(al)
        if alt:
            other=idx//16*16+(idx+7)%16
            assert not set(idx)&set(other)
            rng=np.random.default_rng(241215)
            pos=np.stack([np.sort(rng.choice(np.flatnonzero(al[i]),2048,replace=False)) for i in other])
            idx=other
    return idx,pos
def getmodel(d):
    step,path=models[d];ref=replay/f'replay/{step}_r{d}_eval{d}'
    receipt=json.loads((ref/'receipt.json').read_text())
    h=sha(OLD/path);assert receipt['checkpoint_sha256']==h
    c=torch.load(OLD/path,map_location='cpu',weights_only=False,mmap=True)
    assert (c['state']['step'],c['state']['loops'])==(step,d)
    net=LoopedTransformer(Config(**c['config']));net.load_state_dict(c['model'],strict=True)
    net.eval().requires_grad_(False)
    return net.cuda(),ref,h
def weightbank(net,depth):
    out={};meta={}
    for b in 'QKVO':
        W=getattr(net.layer,'w_'+b.lower()).weight
        u,s,vh=np.linalg.svd(W.cpu().numpy().astype(float),full_matrices=False)
        err=np.abs((u*s)@vh-W.cpu().numpy()).max()
        assert err<1e-9
        e=s*s/(s@s)
        meta[b]={'r_eff':float(np.exp(-e@np.log(e))),'r_abs':float(np.exp(-(s/s.sum())@np.log(s/s.sum()))),'err':float(err)}
        ks={str(t):t for t in [128,256,384,512,576,640,704,768,800,832,864,896,912,928,944,960,976,992,1008,1016]}
        for pct in [90,95,99,99.9]:
            ks['e'+str(pct)]=int(np.searchsorted(np.cumsum(e),pct*.01)+1)
        for tag,k in ks.items():
            out[b,tag]=torch.tensor((u[:,:k]*s[:k])@vh[:k],dtype=torch.float32,device='cuda')
            meta[b][tag]=[k,float(e[:k].sum())]
        print(b,meta[b]['r_eff'],'e99',meta[b]['e99'],flush=True)
    return out,meta
def conditions(depth,mode):
    steps=[1,depth] if depth>1 else [1]
    grid=['128','256','512','768','896']
    if mode=='smoke': return [(1,b,'512','cut')for b in 'QKVO']+[(depth,'V','896','cut')]
    if mode=='grid':return [(t,b,k,'cut') for t in steps for b in 'QKVO' for k in grid]
    if mode=='fine':return [(t,b,str(k),'cut') for t in steps for b in 'QKVO' for k in [384,640,832,928,960,992,1008]]
    if mode=='mid':return [(t,b,k,'cut') for t in [2,3,0] for b in 'QKVO' for k in grid+['960','992']]
    if mode=='energy':return [(t,b,k,'cut') for t in steps for b in 'QKVO' for k in ['e90','e95','e99','e99.9']]
    if mode=='control':return [(t,b,'e99',k)for t in steps for b in 'QKVO' for k in ['scale']+['rand'+str(i)for i in range(8)]]
    raise ValueError(mode)
@torch.inference_mode()
def measure(net,data,pos,d,bank,cs):
    l=net.layer; gen=torch.Generator().manual_seed(121500)
    rots={'rand'+str(i):(torch.randperm(1024,generator=gen).cuda(),torch.randint(0,2,(1024,),generator=gen).cuda().bfloat16()*2-1)for i in range(8)}
    loss=np.empty((len(cs)+1,len(pos),pos.shape[1]),np.float32); acc=np.empty_like(loss,dtype=np.uint8)
    sq=np.zeros((len(cs),2));ti=time.time();bs=4
    for start in range(0,len(data),bs):
        tok=data[start:start+bs].cuda(); ids=tok[:,:-1]
        doc,p=document_ids_and_positions(ids,net.cfg.eot_token);mask=build_attention_mask(doc,net.cfg.document_mask)
        z=net.tok_emb(ids)+net.pos_emb(p)
        col=torch.as_tensor(pos[start:start+bs],device='cuda');row=torch.arange(len(tok),device='cuda')[:,None]
        y=tok[row,col+1]
        def step(x,b='',w=None,ctrl='cut'):
            norm=l.ln_a(x)
            def call(letter,src):
                target=getattr(l,'w_'+letter.lower())
                if b!=letter:return target(src)
                out=F.linear(src,w)
                if ctrl=='cut':return out
                orig=target(src)
                delta=orig-out
                if ctrl=='scale':
                    shift=orig.float()*(torch.linalg.vector_norm(delta.float(),dim=-1,keepdim=True)/torch.linalg.vector_norm(orig.float(),dim=-1,keepdim=True).clamp_min(1e-8))
                    delta=shift.bfloat16()
                else:
                    perm,sign=rots[ctrl];delta=delta[...,perm]*sign
                return orig-delta
            q,k,v=[call(letter,norm).unsqueeze(1)for letter in 'QKV']
            read=F.scaled_dot_product_attention(q,k,v,attn_mask=mask).squeeze(1)
            m=x+call('O',read)
            return m+l.w_2(F.gelu(l.w_1(l.ln_m(m))))
        def score(x,i):
            logits=net.head(net.ln_o(x[row,col]))
            vals=token_nll(logits,y)
            if start==i==0:
                torch.testing.assert_close(vals[:,:12].flatten(),F.cross_entropy(logits[:,:12].flatten(0,1).float(),y[:,:12].reshape(-1),reduction='none'),atol=5e-6,rtol=2e-6)
            loss[i,start:start+bs]=vals.cpu().numpy()
            acc[i,start:start+bs]=(logits.argmax(-1)==y).cpu().numpy()
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            cache=[z]
            for _ in range(d):cache.append(step(cache[-1]))
            if start==0:torch.testing.assert_close(cache[-1],net.states(ids,d),atol=0,rtol=0)
            score(cache[-1],0)
            for i,(t,b,k,ctrl) in enumerate(cs,1):
                x=cache[max(t-1,0)]
                for j in range(max(1,t),d+1):
                    x=step(x,b,bank[b,k],ctrl) if t in [0,j] else step(x)
                score(x,i)
        if not start or (start+bs)%16==0:print('rows',start+len(tok),'of',len(data),'elapsed',round(time.time()-ti,2),flush=True)
    assert np.isfinite(loss).all()
    return loss,acc
def main():
    depth,alt=int(sys.argv[1]),int(sys.argv[2]); idx,pos=panel(alt)
    if 'smoke' in sys.argv:idx,pos=idx[:4],pos[:4]
    data=TokenSequences(str(OLD/'input/bins'),'heldout',CONTEXT).get(idx.tolist())
    net,ref,h=getmodel(depth)
    print('gpu',torch.cuda.get_device_name(),torch.__version__,h,flush=True)
    bank,meta=weightbank(net,depth)
    for mode in sys.argv[3:]:
        tag=f'r{depth}_p{alt}_{mode}'
        if (RUN/(tag+'.json')).exists():print('kept',tag);continue
        cs=conditions(depth,mode);print(tag,len(cs)+1,flush=True)
        loss,acc=measure(net,data,pos,depth,bank,cs)
        baseline=np.load(ref/'nll.npy',mmap_mode='r')[idx[:,None],pos]
        diff=loss[0]-baseline
        print('native, reference mae, signed, max',loss[0].mean(),abs(diff).mean(),diff.mean(),abs(diff).max(),flush=True)
        assert abs(diff).mean()<.03 and abs(diff.mean())<.003
        np.savez(RUN/(tag+'.npz'),loss=loss,acc=acc,idx=idx,pos=pos)
        (RUN/(tag+'.json')).write_text(json.dumps(dict(cs=cs,meta=meta,model_sha=h,mae=float(abs(diff).mean()),device=torch.cuda.get_device_name(),code_sha=sha(Path(__file__)),n=len(pos)),indent=1))
if __name__=='__main__':main()
