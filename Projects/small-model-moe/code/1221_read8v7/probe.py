"""Replay deployed LoopA forward control flow in FP32. Freeze KV and intervene at L8."""
import ast, hashlib, os, time, sys
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from model import (build_model, native_sdpa, softcap_sdpa, causal_mask, unit_rms)
from v6score import load_net

R = Path('/data/250010109/MoE_Router/experiments')
O = Path(sys.argv[1])
P = 128
CASES = ['base','full','unet2','nomix','latest','full30','latest30']
def flex(q,k,v,score_mod,block_mask,enable_gqa):
    return (native_sdpa if score_mod is None else softcap_sdpa)(q,k,v,block_mask)

def load(case):
    arm=case.removesuffix('30')
    v7=arm in ('base','nomix','unet2')
    code=R/('1220_nomix' if arm in ('nomix','latest') else '1220_pair')/'d384'
    path=code/'src/v7_arch.py'
    step=30518 if case.endswith('30') else 6000
    ck=(code if v7 else R/'1219_v6_long/reserved384c')/('run_'+arm)/f'weights_{step:06d}.pt'
    if v7:
        obj=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
        cfg=dict(obj['config']['model'])
        assert obj['step']==step and list(obj['arms'])==[arm]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==obj['config']['source_sha256'][path.name]
        assert cfg['stride']==(2 if arm=='unet2' else 1)
        assert not any(cfg[k] for k in ('ngram','aux_ntp','kv_rank')) and cfg['residual']==384
        cfg.update(l0_scale_max=1.6,body_scale_max=2.4)
        net=build_model('latest' if arm=='nomix' else 'v6',cfg)
        net.load_state_dict(obj['arms'][arm],strict=True)
        net=net.cuda().eval()
    else:
        net=load_net(ck)
        assert net.checkpoint_step==step
    assert net.ref_set=={1,2,4,7 if v7 else 6} and net.swa_window==256
    net.stride=2 if arm=='unet2' else 1
    net.aux_ntp=net.rank=net.order=net.narrow=0
    net._get_block_mask=causal_mask_adapter=lambda n,w,d:causal_mask(n,d,w)
    # Extract the saved entry points only. Avoid importing the training stack.
    code_text=path.read_text()
    tree=ast.parse(code_text)
    def function(name):
        f,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name]
        return ast.get_source_segment(code_text,f)
    env=dict(torch=torch,F=F,unit_rms=unit_rms,_flex_attn_compiled=flex,_softcap_12=True,P=P)
    exec(function('expand_completed'),env)
    body=function('forward')
    assert body.count('f, _ = self.ffn(')==1 and body.count('sources.append(unit_rms(x))')==1
    body=body.replace('f, _ = self.ffn(','f = self.ffn(')
    body=body.replace('sources.append(unit_rms(x))','''sources.append(unit_rms(x))
            if t == 5:
                assert T == length // s
            if t == 7:
                assert T == length
                snap = (x[:,P:], [z[:,P:] for z in sources], k, values, y[:,:,P:])
            if t == 8:
                assert torch.equal(k,snap[2]) and torch.equal(values,snap[3])
                snap += (y[:,:,P:], x[:,P:])
            if t == 9:
                return snap + (x[:,P:],)''')
    exec(body,env)
    return net,env['forward']

def evaluate(net,forward,rows,verify):
    x, labels=rows[:,:-1], rows[:,P+1:]
    z7,src,k,v,r7,r8,ref8,ref9=forward(net,x)
    mask=causal_mask(k.shape[2],k.device)[P:]
    def layer(t,h,s,read=None,att=True,moe=True):
        j=net.body_layer_map[t-1]
        if att:
            xn=net.n1[t](h+net.tokmix_alpha_attn[t]*net.tok_mixer_attn(t,s))
            if read is None:
                q=net._proj_q(xn,net.cos[:,:,P:x.size(1)],net.sin[:,:,P:x.size(1)],net.body_wq[j],t,j)
                read=native_sdpa(q,k,v,mask)
            g=net.q_gates[t-1](xn).sigmoid().transpose(1,2).unsqueeze(-1)
            def flat(y): return y.transpose(1,2).flatten(2)
            a,b=read.chunk(2,-1)
            u=flat(g*net.yn_raw(a))*net.raw_scale[t-1]
            w=flat((1-g)*net.yn_src(b))*net.og_body[j](xn)
            h=h+net.body_wo[j](w+u)
        if moe:
            xf=net.n2[t](h+net.tokmix_alpha_ffn[t]*net.tok_mixer_ffn(t,s))
            h=h+net.ffn(xf,t,net.shared_stage_map[t])
        return h
    def l9(h):return layer(9,h,src+[unit_rms(h)])
    def logits(h):return net.head(net.nf(h)).double().log_softmax(-1)
    def loss(lp):return -lp.gather(-1,labels[...,None]).squeeze(-1)
    orig=layer(8,z7,src)
    h9=l9(orig)
    lp=logits(h9)
    gold=loss(lp)
    result={'target':labels,'A':gold,'referr':(gold-loss(logits(ref9))).abs(),
            'relative':(r7-r8).transpose(1,2).flatten(2).norm(dim=-1)/r8.transpose(1,2).flatten(2).norm(dim=-1)}
    if verify and net.stride==1:
        other=net(x)[:,P:].double().log_softmax(-1)
        assert (loss(other)-gold).abs().mean()<.001
    for name,z in [('B',layer(8,z7,src,r7)),('C',layer(8,z7,src,att=False)),
                   ('D',layer(8,z7,src,r8,moe=False)),('E',z7),('p05',layer(8,z7,src,r8.lerp(r7,.05)))]:
        new=l9(z)
        for key,h in [(name,new),('fix_'+name,h9+(z-orig))]:
            if key in ('fix_C','fix_D'): continue
            p=logits(h)
            result[key]=loss(p)
            result['kl_'+key]=(lp.exp()*(lp-p)).sum(-1)
            result['top_'+key]=p.argmax(-1)
    result['top_A']=lp.argmax(-1)
    return {n:t.cpu().numpy() for n,t in result.items()}

@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(122107)
    for case in sys.argv[2:] or CASES:
        start=time.time()
        net,forward=load(case)
        print(case,net.ref_set,net.stride,'loaded',time.time()-start)
        for domain in ['dclm','news','wiki','math']:
            dest=O/f'{case}_{domain}.npz'
            if dest.exists(): continue
            panel=np.load(O/f'data_{domain}.npz')
            rows=torch.tensor(panel['ids'],device='cuda',dtype=torch.long)
            batches=[evaluate(net,forward,x,i==0) for i,x in enumerate(rows.split(32))]
            values={n:np.concatenate([b[n] for b in batches]) for n in batches[0]}
            assert all(np.isfinite(v).all() for v in values.values())
            err=values['referr'].mean()
            assert err<.001,err
            if case.endswith('30') and domain=='dclm':
                old=[np.load(R/'1221_read8'/f'{case[:-2]}_{i}.npz') for i in (256,768)]
                for name in ['A','B','C','D','E','p05','fix_p05']:
                    gap=np.abs(values[name]-np.concatenate([o['nll_'+name] for o in old])).mean()
                    assert gap<.00045,(name,gap)
            print(case,domain,len(rows),'mae',err,'elapsed',round(time.time()-start,2))
            np.savez_compressed(dest,**values)
        del net,forward
if __name__=='__main__':main()
