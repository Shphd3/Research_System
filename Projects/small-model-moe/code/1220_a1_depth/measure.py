"""Measure frozen A1 values with a completed prefix, one changed read at a time."""
import argparse,hashlib,sys,os,json,time,math,ast
from pathlib import Path
from dataclasses import dataclass,asdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT=Path(os.environ['A'])
OUT=ROOT/'results'
IN=ROOT/'input'
P,D,T=256,1024,64
START=1+P  # EOT is kept outside the V budget
NAMES=['A256','A528','A768','B','C']
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for piece in iter(lambda:f.read(1048576),b''):h.update(piece)
    return h.hexdigest()
# Only the reviewed architecture, excluding all training, data and launch code.
assert sha(IN/'source.tar')=='2798575336b3232fbd39636af08ed7a548237eb87585b3ed93f19110a3dab629'
src=(IN/'trainer_open.py').read_text()
model_src=src[src.index('@dataclass\nclass Config:'):src.index('# 2. ')]
assert [n.name for n in ast.parse(model_src).body]==['Config','document_ids_and_positions','build_attention_mask','LoopedLayer','LoopedTransformer']
exec(model_src)
def panel():
    files=sorted(IN.glob('global*bin'))
    arrays=[np.fromfile(f,dtype='<u2') for f in files]
    assert [len(b) for b in arrays]==[1888909,1995536,1982128]
    seen=set()
    eligible=[]
    for j,b in enumerate(arrays):
        starts=np.flatnonzero(b==50256)
        assert starts[0]==0
        for i,end in zip(starts,starts[1:]): # deliberately skip the last incomplete span
            if end-i<START+T+1:continue
            x=b[i:i+START+T+1]
            if x.tobytes() in seen:continue
            seen.add(x.tobytes())
            eligible.append((j,int(i),x))
    rng=np.random.default_rng(1220)
    sample=[eligible[i] for i in rng.permutation(len(eligible))[:1280]]
    assert len(sample)==1280
    a=np.stack([e[2] for e in sample])
    assert (a[:,0]==50256).all() and a[:,1:].max()<50256
    meta={'eligible':len(eligible),'panel_hash':hashlib.sha256(a.tobytes()).hexdigest(),
          'files':{p.name:sha(p) for p in files},'starts':[[j,i] for j,i,_ in sample]}
    return torch.tensor(a.astype(np.int64),device='cuda'),meta

def qkv(layer,h):
    z=layer.ln_a(h)
    return layer.w_q(z),layer.w_k(z),layer.w_v(z)
def finish(layer,h,a):
    m=h+layer.w_o(a)
    return m+layer.w_2(F.gelu(layer.w_1(layer.ln_m(m))))
def run(model,x):
    layer=model.layer
    h=model.tok_emb(x)+model.pos_emb.weight[:x.size(1)]
    states=[]
    for _ in range(4):
        q,k,v=qkv(layer,h)
        a=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=True)[:,0]
        states.append((h,q,k,v,a))
        h=finish(layer,h,a)
    return states,model.head(model.ln_o(h[:,START:]))
def direct(q,k,v):
    return F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=True)[:,0]
def replay(model,states,r,vp):
    # Never mix completed-prefix means into prefix computations.
    # Recompute the suffix at the changed round, then recompute later K,Q,V on the suffix only.
    layer=model.layer
    h,q,k,v,a=states[r]
    a1=direct(q,k,torch.cat([v[:,:1],vp,v[:,START:]],1))[:,START:]
    h=finish(layer,h[:,START:],a1)
    for j in range(r+1,4):
        _,q0,k0,v0,_=states[j]
        qn,kn,vn=qkv(layer,h)
        q=torch.cat([q0[:,:START],qn],1)
        k=torch.cat([k0[:,:START],kn],1)
        v=torch.cat([v0[:,:START],vn],1)
        h=finish(layer,h,direct(q,k,v)[:,START:])
    return model.head(model.ln_o(h)),a1
def vec_energy(x):
    return x.square().sum(-1).mean(-1)
def common(x):
    y=x-x.mean(1,keepdim=True)
    b=vec_energy(y.reshape(len(y),8,32,-1).mean(2))
    c=vec_energy(y.reshape(len(y),32,8,-1).mean(1))
    return b,c
def moments(v,s,g):
    x=v.reshape(-1,D).double()
    s.add_(x.sum(0))
    g.addmm_(x.T,x)
def spectrum(g,s,n):
    cov=g/n-torch.outer(s/n,s/n)
    lam,w=torch.linalg.eigh(cov)
    lam=lam.flip(0).clamp(min=0)
    ratios=lam.cumsum(0)/lam.sum()
    return (s/n).float(), w.flip(1).float().contiguous(), {
        'pr':(lam.sum().square()/lam.square().sum()).item(),
        'd90':int((ratios<.90).sum())+1,'d95':int((ratios<.95).sum())+1,
        'ev528':ratios[527].item(),'spectrum':lam.cpu().tolist()}
def code(z,arm):
    if arm.startswith('A'):
        c=z[:,:,:int(arm[1:])].half().contiguous()
        recon=F.pad(c.float(),(0,D-c.size(-1)))
        size=c.numel()*c.element_size()//len(z)
    else:
        c=z[:,:,:512].half().contiguous()
        tail=z[:,:,512:]
        if arm=='B':
            b=tail.reshape(len(c),8,32,512).mean(2).half()
            rem=b.repeat_interleave(32,1)
        elif arm=='C':
            b=tail.reshape(len(c),32,8,512).mean(1).half()
            rem=b.repeat(1,32,1)
        else:
            raise ValueError(arm)
        recon=torch.cat([c,rem],-1).float()
        size=(c.numel()+b.numel())*2//len(z)
    assert size=={'A256':131072,'A528':270336,'A768':393216,'B':270336,'C':270336}[arm]
    return recon


def score(logits,y):
    lp=F.log_softmax(logits,dim=-1)
    loss=-lp.gather(-1,y[...,None]).squeeze(-1)
    return lp,loss
def calib(net,panel,bs):
    s=torch.zeros(4,D,dtype=torch.float64,device='cuda')
    g=torch.zeros(4,D,D,dtype=torch.float64,device='cuda')
    for ids in panel.split(bs):
        st,_=run(net,ids[:,:START])
        for r,(_,_,_,v,_) in enumerate(st):
            moments(v[:,1:START],s[r],g[r])
    return [spectrum(g[r],s[r],len(panel)*P) for r in range(4)]
def verify(net,x):
    y=x[:2,:-1]
    st,ref=run(net,y)
    orig=net(y,4)[:,START:]
    err=(orig-ref).abs().max().item()
    assert err < 1e-3,err
    same=[]
    for r,(_,q,k,v,_) in enumerate(st):
        vp=v[:,1:START]
        out,_=replay(net,st,r,vp)
        same.append(float((ref-out).abs().max()))
        assert same[-1]<1e-3,same
        # Independent brute-force replay including the whole prefix. Only future queries see the change.
        vp=vp.roll(5,1)
        h=st[r][0]
        att=direct(q,k,torch.cat([v[:,:1],vp,v[:,START:]],1))
        h=finish(net.layer,h,torch.cat([st[r][4][:,:START],att[:,START:]],1))
        mask=torch.ones(1,1,y.shape[1],y.shape[1],device=y.device,dtype=torch.bool).tril()
        for _ in range(3-r): h=net.layer(h,mask)
        brute=net.head(net.ln_o(h[:,START:]))
        check,_=replay(net,st,r,vp)
        diff=(brute-check).abs().max().item()
        assert diff<1e-3,diff
        same.append(diff)
    return {'native_max':err,'round_trip_and_perturbation_max':same}
@torch.inference_mode()
def measure(net,x,bases,batch):
    sm=torch.zeros(4,D,dtype=torch.float64,device='cuda')
    gram=torch.zeros(4,D,D,dtype=torch.float64,device='cuda')
    data={}
    def put(key,val):
        data.setdefault(key,[]).append(val.detach().double().cpu().numpy())
    for i,ids in enumerate(x.split(batch)):
        states,lg=run(net,ids[:,:-1])
        y=ids[:,START+1:]
        lp,base=score(lg,y)
        p=lp.exp()
        put('base',base.mean(1))
        for r,(_,_,_,v,a) in enumerate(states):
            v=v[:,1:START]
            mu,w,_=bases[r]
            moments(v,sm[r],gram[r])
            z=(v-mu)@w
            energy=vec_energy(v)
            v0=v-v.mean(1,keepdim=True)
            k=v0@v0.transpose(-1,-2)
            pre='r%d_'%(r+1)
            put(pre+'pr',k.diagonal(dim1=-2,dim2=-1).sum(1).square()/k.square().sum((1,2)))
            b,c=common(v)
            tb,tc=common(z[:,:,512:])
            put(pre+'x',(b-c)/energy)
            put(pre+'xt',(tb-tc)/energy)
            put(pre+'b',b/energy)
            put(pre+'c',c/energy)
            put(pre+'global',v.mean(1).square().sum(-1)/energy)
            put(pre+'cos',F.cosine_similarity(v[:,1:],v[:,:-1],dim=-1).mean(-1))
            att=a[:,START:]
            for arm in NAMES:
                recon=code(z,arm)@w.T+mu
                put(pre+arm+'_v',vec_energy(recon-v)/energy)
                pred,read=replay(net,states,r,recon)
                put(pre+arm+'_read',vec_energy(read-att)/vec_energy(att))
                logp,change=score(pred,y)
                put(pre+arm+'_kl',((lp-logp)*p).sum(-1).mean(-1))
                put(pre+arm+'_delta',(change-base).mean(-1))
                put(pre+arm+'_first16',(change-base)[:,:16].mean(-1))
                del pred,logp
        if i%8==0:print(time.strftime('%T'),'eval',i*batch,flush=True)
    vals={k:np.concatenate(v) for k,v in data.items()}
    assert all(np.isfinite(v).all() and v.shape==(len(x),) for v in vals.values())
    return vals,[spectrum(gram[j],sm[j],P*len(x))[2] for j in range(4)]

@torch.inference_mode()
def main():
    par=argparse.ArgumentParser()
    par.add_argument('--step',type=int,required=True)
    par.add_argument('--bs',type=int,default=16)
    par.add_argument('--pilot',action='store_true')
    args=par.parse_args()
    torch.manual_seed(1220)
    torch.backends.cuda.matmul.allow_tf32=False
    x,meta=panel()
    net=LoopedTransformer(Config()).eval()
    if args.step:
        path=IN/('model_%d.pt'%args.step)
        ck=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
        assert ck['step']==args.step and ck['loops']==4
        meta.update({k:v for k,v in ck.items() if k!='model'})
        meta.update(sha256=sha(path),gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__))
        net.load_state_dict(ck['model'],strict=True)
    else:
        assert args.pilot
    net.cuda()
    print('params',net.num_weights()['total'],flush=True)
    meta['verify']=verify(net,x)
    print(meta['verify'],flush=True)
    bases=calib(net,x[:32] if args.pilot else x[:256],args.bs)
    data,spectra=measure(net,x[256:272] if args.pilot else x[256:],bases,args.bs)
    if args.pilot:
        print('pilot ok',len(data))
        return
    meta['calib']=[u[-1] for u in bases]
    meta['eval']=spectra
    print('base',data['base'].mean(),'peak',torch.cuda.max_memory_allocated())
    (OUT/f'{args.step}.json').write_text(json.dumps(meta,ensure_ascii=False))
    np.savez(OUT/f'{args.step}.npz',**data)
if __name__=='__main__':main()

