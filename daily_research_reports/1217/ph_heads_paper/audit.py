"""Deterministic CPU equivalence test for the schematic. No checkpoint or corpus is read."""
from pathlib import Path
import sys, hashlib, csv, json
import torch
from torch.nn import functional as fn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LIVE = REPO / 'Projects/small-model-moe/code/1217_unet_moe'
FROZEN = REPO.parent / 'MoE_Router/experiments/1217_unet_moe/remote/n10e'
CODE = FROZEN / 'release'
cfgpath = FROZEN / 'results/train/2841_base_02_ph_heads/config.json'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def config():
    files = ['per_layer.py','pyramid.py','phase_layout.py','joint_query.py']
    rec = json.loads((CODE / 'n10e.json').read_text())
    assert rec==json.loads((LIVE/'recipes/n10e.json').read_text())
    for f in files:
        assert sha(CODE/f)==sha(LIVE/f), f
    deploy = json.loads(cfgpath.read_text())
    assert deploy['label']=='ph_heads' and not deploy['smoke']
    one, = (m.copy() for m in rec['models'] if m['label']=='ph_heads')
    one.pop('label')
    arch = {**rec['base'], **one}
    assert all(deploy['arch'][k]==v for k,v in arch.items())
    full = dict(deploy['arch'])
    assert full.pop('engine')=='per_layer'
    assert (full['balance'],deploy['lb'])==('aux',0.01)
    assert (full['dim'],full['depth'],full['heads'],full['span'],full['vocab'])==(256,3,4,256,8192)
    assert (full['hidden'],full['experts'],full['topk'])==(256,4,2)
    assert (full['lexical'],full['rotary'],full['rotary_layers'],full['last_phase'])==(True,True,'rrr','heads')
    assert (full['match'],full['coupling'],full['condition'],full['first_window'])==('fg','stack','g',16)
    assert all(v not in full for v in ('scales','relation','resolution'))
    return full, {str(p):sha(p) for p in [*[CODE/f for f in files],CODE/'n10e.json',cfgpath]}

@torch.no_grad()
def check(arch):
    # Compare the frozen implementation with a separate explicit tensor expression.
    sys.path.insert(0,str(CODE))
    from per_layer import PerLayer
    torch.manual_seed(12341)
    torch.set_num_threads(1)
    model=PerLayer(**arch).double().eval()
    assert all(p.requires_grad for p in model.parameters())
    par=sum(p.numel() for p in model.parameters())
    assert par==6558464
    B,T,D,H=1,256,256,4
    ids=(torch.arange(T)*71+33)[None]%8192
    got=model(ids,trace=True)
    prm=dict(model.named_parameters())
    err={}
    def compare(key,a,b):
        err[key]=float((a-b).abs().max())
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
    def rms(y,name):
        return y/torch.sqrt(y.square().mean(-1,keepdim=True)+1e-6)*prm[name+'.weight']
    def layout(x):
        return x.reshape(B,T,H,64).transpose(1,2)
    pos=torch.arange(T,dtype=torch.float64)
    omega=10000.**(-torch.arange(32,dtype=torch.float64)/32.)
    angle=pos[:,None]*omega[None,:]
    rotation=torch.polar(torch.ones_like(angle),angle)
    def rope(x,n):
        u=torch.view_as_complex(x[:,:n].unflatten(-1,(-1,2)))
        z=torch.view_as_real(u*rotation).flatten(-2)
        return torch.cat([z,x[:,n:]],1)
    assert len({id(l.router.weight) for l in model.layers})==3
    assert len({id(l.expert_w1) for l in model.layers})==3
    assert prm['lm_head.weight'] is not prm['tok_emb.weight']
    E=prm['tok_emb.weight'][ids]
    h=E
    aux=[]
    for i in range(3):
        prefix=f'layers.{i}.'
        def proj(x,name):
            return x@prm[prefix+'attn.'+name].T
        def norm(x):
            return rms(x,prefix+'norm1')
        x=norm(h)
        if i<2:
            q=layout(proj(x,'q_proj.weight'))
        else:
            assert h is G
            uf=proj(norm(F),'q_proj.fine').reshape(B,T,H,32)
            ug=proj(x,'q_proj.context').reshape(B,T,H,32)
            q=torch.cat([uf,ug],-1).transpose(1,2)
            compare('Q takes first half from F',got['q_input'],F)
            compare('Q takes second half from G',got['q_condition'],G)
            compare('K from G',got['k_input'],G)
        k=layout(proj(x,'k_proj.weight'))
        v=proj(x if i<2 else norm(E),'v_proj.weight')
        compare(f'L{i+1} V',got['values'][:,:,i],v)
        n=4 if i<2 else 2
        q,k=rope(q,n),rope(k,n)
        raw=q@k.transpose(-1,-2)
        if i==2:
            both=q[...,:32]@k[...,:32].transpose(-1,-2)+q[...,32:]@k[...,32:].transpose(-1,-2)
            compare('two aligned contributions before softmax',both,raw)
        diff=pos[:,None]-pos[None,:]
        keep=diff>=0
        if i==0:keep=keep&(diff<16)
        assert int(keep[19].sum())==(16 if i==0 else 20)
        w=(raw/8).masked_fill(~keep,-torch.inf).softmax(-1)
        assert torch.count_nonzero(w[:,:,~keep])==0
        read=(w@layout(v)).transpose(1,2).reshape(B,T,D)
        r=h+proj(read,'o_proj.weight')
        x=rms(r,prefix+'norm2')
        s=x@prm[prefix+'router.weight'].T
        compare(f'L{i+1} router logits',s,got['scores'][:,:,i])
        order=s.argsort(-1,descending=True)[...,:2]
        a=torch.zeros_like(s).scatter(-1,order,s.gather(-1,order).softmax(-1))
        compare(f'L{i+1} expert weights',a,got['weights'][:,:,i])
        h=r.clone()
        for j in range(4):
            y=fn.gelu(x@prm[prefix+'expert_w1'][j])@prm[prefix+'expert_w2'][j]
            h=h+a[...,j,None]*y
        freq=(a>0).double().sum((0,1))/(2*B*T)
        aux.append(4*freq.dot(s.softmax(-1).mean((0,1))))
        if i==0:
            F=h
            compare('F',h,got['fine'])
        elif i==1:
            G=h
            compare('G',h,got['context'])
    compare('final logits',rms(h,'final_norm')@prm['lm_head.weight'].T,got['logits'])
    compare('load balancing auxiliary',torch.stack(aux).mean(),got['aux'])
    changed=ids.clone()
    changed[:,20:]=(changed[:,20:]+137)%8192
    alt=model(changed,trace=True)
    compare('unchanged logits at positions 1-20 after changing positions 21-256',got['logits'][:,:20],alt['logits'][:,:20])
    return dict(mode='CPU float64, synthetic IDs, newly initialized model, no training or quality measurement',
                parameters=par,trainable=par,tensor=[B,T,D],attention=[B,H,T,T],logits=list(got['logits'].shape),
                tolerance=1e-10,max_abs=max(err.values()),errors=err)
if __name__=='__main__':
    arch,src=config()
    proof=check(arch)
    (HERE/'forward-audit.json').write_text(json.dumps(dict(proof,arch=arch,sources=src,torch=str(torch.__version__)),indent=2)+'\n')
    print('Parameter count',proof['parameters'],'Maximum absolute error',proof['max_abs'])

