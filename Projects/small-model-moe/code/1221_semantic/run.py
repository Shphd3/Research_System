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
P = 0
CASES = ['base','full','unet2','nomix','latest','full30','latest30']
def flex(q,k,v,score_mod,block_mask,enable_gqa):
    return (native_sdpa if score_mod is None else softcap_sdpa)(q,k,v,block_mask)

def load(case,step):
    arm=case.removesuffix('30')
    v7=arm in ('base','nomix','unet2')
    code=R/('1220_nomix' if arm in ('nomix','latest') else '1220_pair')/'d384'
    path=code/'src/v7_arch.py'

    ck=(code if v7 else R/'1219_v6_long/reserved384c')/('run_'+arm)/f'weights_{step:06d}.pt'
    meta=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
    cfg=meta['config']
    assert cfg['model']['seed']==42 and cfg['effective_tokens_per_update']==130944 and cfg['data_sha256']['train.bin']=='e27619468cdd12411821b49b1c57caea03deb4ebfa7b1b78c835e518c911a5ed'
    assert list(meta['arms'])==[arm]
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
            if t == 0: track=[]
            pos=(last+1)//s-1 if 4<=t<7 else last
            track.append(x[torch.arange(B,device=x.device),pos])
            if t == 5:
                assert T == length // s
            if t == 7:
                assert T == length
                snap = (x[:,P:], [z[:,P:] for z in sources], k, values, y[:,:,P:])
            if t == 8:
                assert torch.equal(k,snap[2]) and torch.equal(values,snap[3])
                snap += (y[:,:,P:], x[:,P:])
            if t == 9:
                return snap + (x[:,P:],torch.stack(track,dim=1))''')
    exec(body,env)
    return net,env['forward']

import json
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(R/'1219_loop/hrj/gpt2-tokenizer.json'))
rows=json.loads((O/'panel.json').read_text())
def replay(net,f,part,task):
    inp=[torch.tensor(tok.encode(r['text'],add_special_tokens=False).ids,dtype=torch.long) for r in part]
    x=torch.nn.utils.rnn.pad_sequence(inp,batch_first=True).cuda()
    idx=torch.tensor([len(t)-1 for t in inp],device=x.device)
    b=torch.arange(len(part),device=x.device)
    f.__globals__['last']=idx
    z,s,k,v,r7,r8,h8,h9,track=f(net,x)
    if task=='math':return {'h':track.cpu().numpy()}
    get=lambda t:t[b,idx][:,None,:]
    z,s,r7,h8,h9=get(z),[get(t) for t in s],r7.transpose(1,2)[b,idx].unsqueeze(2),get(h8),get(h9)
    assert torch.equal(z[:,0],track[:,7]) and torch.equal(h8[:,0],track[:,8])
    cos=net.cos[0,0,idx][:,None,None];sin=net.sin[0,0,idx][:,None,None]
    mask=causal_mask(x.size(1),x.device)[idx][:,None,None]
    def layer(t,h,hist,read=None,moe=True):
        j=net.body_layer_map[t-1]
        xn=net.n1[t](h+net.tokmix_alpha_attn[t]*net.tok_mixer_attn(t,hist))
        if read is None:
            q=net._proj_q(xn,cos,sin,net.body_wq[j],t,j)
            read=native_sdpa(q,k,v,mask)
        g=net.q_gates[t-1](xn).sigmoid().transpose(1,2).unsqueeze(-1)
        a,d=read.chunk(2,-1)
        flat=lambda y:y.transpose(1,2).flatten(2)
        h=h+net.body_wo[j](flat(g*net.yn_raw(a))*net.raw_scale[t-1]+flat((1-g)*net.yn_src(d))*net.og_body[j](xn))
        if moe:
            ff=net.n2[t](h+net.tokmix_alpha_ffn[t]*net.tok_mixer_ffn(t,hist))
            h=h+net.ffn(ff,t,net.shared_stage_map[t])
        return h
    ids=torch.tensor([r['labels'] for r in part],device=x.device)
    logits=lambda h:net.head(net.nf(h))[:,0].gather(-1,ids)
    def finish(h,hist=s):
        return logits(layer(9,h,hist+[unit_rms(h)]))
    result=dict(A=logits(h9),B=finish(layer(8,z,s,r7)),D=finish(layer(8,z,s,moe=False)),E=finish(z),h=track)
    result['err']=(result['A']-finish(layer(8,z,s))).abs()
    # last position is the only edited site. KV and earlier residuals stay with recipient.
    t=b%4
    other=b-t+(t+1)%4
    if task=='topic':
        # one group = 8 subclasses x 4 rewordings
        donors={'same':other,'fine':other^4,'far':other^8,'new':other^32,'farnew':other^40}
    else:
        donors={'same':other,'far':other^4}
    delta=h8-z
    for name,i in donors.items():
        hist=s[:-1]+[unit_rms(z[i])]
        result['p7_'+name]=finish(layer(8,z[i],hist),hist)
        result['p8_'+name]=finish(h8[i])
        change=delta[i]-delta
        result['d_'+name]=finish(h8+change)
        eps=torch.randn_like(change)
        result['rnd_'+name]=finish(h8+F.normalize(eps,dim=-1)*change.norm(dim=-1,keepdim=True))
        result['mag_'+name]=change.norm(dim=-1).squeeze(1)
    return {key:t.cpu().numpy() for key,t in result.items()}
@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    for case in sys.argv[2:]:
        arm,step=case.split('-')
        t=time.time()
        net,f=load(arm,int(step))
        torch.manual_seed(122112)
        print(case,'loaded',time.time()-t)
        for task,batch in [('topic',64),('bind',64),('math',64)]:
            dest=O/f'{case}_{task}.npz'
            if dest.exists():continue
            part=[r for r in rows if r['task']==task]
            outputs=[replay(net,f,part[i:i+batch],task) for i in range(0,len(part),batch)]
            res={k:np.concatenate([r[k] for r in outputs]) for k in outputs[0]}
            assert all(np.isfinite(y).all() for y in res.values())
            err=res.get('err',np.zeros(1)).mean()
            assert err<.001,err
            print(case,task,len(part),err,round(time.time()-t,2))
            np.savez(dest,**res)
        del net,f
if __name__=='__main__':run()
