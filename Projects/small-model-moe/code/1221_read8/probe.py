"""Test whether recomputing a late attention read is necessary with frozen KV."""
from pathlib import Path
import math
import os
import numpy as np
import torch
from transfer import capture, stage, P
from model import native_sdpa, causal_mask, expand_kv, unit_rms
from v6score import load_net

def components(net, hist, k, v, t, mask):
    src = [unit_rms(z) for z in hist]
    b = net.body_layer_map[t-1]
    xn = net.n1[t](hist[-1]+net.tokmix_alpha_attn[t]*net.tok_mixer_attn(t,src))
    q = net._proj_q(xn,net.cos[:,:,P:k.size(2)],net.sin[:,:,P:k.size(2)],net.body_wq[b],t,b)
    read = native_sdpa(q,k,v,mask)
    keys, vals = expand_kv(q,k,v)
    weights = ((q @ keys.mT)/math.sqrt(net.dh)).masked_fill(~mask,-torch.inf).softmax(-1)
    torch.testing.assert_close(weights @ vals, read, rtol=1e-4, atol=2e-5)
    return xn, read, weights

def evaluate(net, ids):
    x, label = ids[:,:-1], ids[:,P+1:]
    assert x.shape[1] <= net.swa_window and net.ref_set == {1,2,4,6}
    hist, _, _, k, v = capture(net,x)
    mask = causal_mask(k.size(2), k.device)[P:]
    hist.append(stage(net,hist,k,v,6)[0])
    _, r7, a7 = components(net,hist,k,v,7,mask)
    hist.append(stage(net,hist,k,v,7)[0])
    xn, r8, a8 = components(net,hist,k,v,8,mask)
    b = net.body_layer_map[7]
    g = net.q_gates[7](xn).sigmoid().transpose(1,2).unsqueeze(-1)
    mix = net.tokmix_alpha_ffn[8]*net.tok_mixer_ffn(8,[unit_rms(z) for z in hist])
    def flatten(y):
        return y.transpose(1,2).reshape(len(x),label.size(1),-1)
    def layer8(read, moe=True):
        z = hist[-1]
        if read is not None:
            y0,y1 = read.chunk(2,-1)
            y = flatten((1-g)*net.yn_src(y1))*net.og_body[b](xn)
            y = y + flatten(g*net.yn_raw(y0))*net.raw_scale[7]
            z = z + net.body_wo[b](y)
        if moe:
            z = z + net.ffn(net.n2[8](z+mix),8,net.shared_stage_map[8])
        return z
    def layer9(h):
        return stage(net,hist+[h],k,v,9)[0]
    h8 = layer8(r8)
    torch.testing.assert_close(h8,stage(net,hist,k,v,8)[0])
    h9 = layer9(h8)
    def logits(z):
        return net.head(net.nf(z))
    def nll(lp):
        return -lp.gather(-1,label[...,None]).squeeze(-1)
    base = logits(h9).double().log_softmax(-1)
    top = base.argmax(-1)
    native = nll(net(x)[:,P:].double().log_softmax(-1))
    out = {'native':native, 'target':label, 'tv':(a8-a7).abs().sum(-1).mean(1)/2,
           'rel':flatten(r8-r7).norm(dim=-1)/flatten(r8).norm(dim=-1)}
    def save(name,z):
        lp = logits(z).double().log_softmax(-1)
        out['nll_'+name] = nll(lp)
        out['kl_'+name] = (base.exp()*(base-lp)).sum(-1)
        out['top_'+name] = lp.argmax(-1)
    save('A',h9)
    for name, z in [('B',layer8(r7)),('C',layer8(None)),('D',layer8(r8,False)),
                    ('E',hist[-1]),('p05',layer8(r8.lerp(r7,.05))),
                    ('p50',layer8(r8.lerp(r7,.50))),('p95',layer8(r8.lerp(r7,.95)))]:
        final = layer9(z)
        save(name,final)
        # Hold the native total residual increment at L9 fixed.
        save('fix_'+name,h9+(z-h8))
        out['h8_'+name]=(z-h8).norm(dim=-1)
        out['h9_'+name]=(final-h9).norm(dim=-1)
    return {key:t.cpu().numpy() for key,t in out.items()}

@torch.inference_mode()
def main():
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(122108)
    root = Path(os.environ['OUT'])
    rows = np.load(Path(os.environ['TD'])/'test_384.npy')[:,:145].astype('int64')
    pick = np.r_[256:512,768:1024]
    assert len(np.unique(rows[pick,:128],axis=0)) == 512
    for arm in ('full','latest'):
        net = load_net(Path(os.environ['W'])/('run_'+arm)/'weights_030518.pt')
        assert net.checkpoint_step == 30518 and net.arm == ('v6' if arm=='full' else arm)
        print(arm,net.swa_window,net.swa_loops,net.body_layer_map)
        old = np.load(Path(os.environ['W']).parents[1]/'1221_link'/f'transfer_{arm}.npz')
        np.testing.assert_array_equal(old['rows'],rows[pick[:256]])
        for start in (256,768):
            ids = torch.tensor(rows[start:start+256],device='cuda')
            batches = [evaluate(net,x) for x in ids.split(16)]
            result = {key:np.concatenate([b[key] for b in batches]) for key in batches[0]}
            assert all(np.isfinite(t).all() for t in result.values())
            err = abs(result['nll_A']-result['native'])
            print(arm,start,'native mae,max',err.mean(),err.max())
            assert err.mean()<.001
            if start==256:
                for new,oldkey in [('A','native'),('E','skip8')]:
                    gap=abs(result['nll_'+new]-old['nll'][:,list(old['names']).index(oldkey)])
                    print('old result',new,'mae,max',gap.mean(),gap.max())
                    assert gap.mean()<.00045
            np.savez_compressed(root/f'{arm}_{start}.npz',idx=np.arange(start,start+256),**result)
            print({n:round((result['nll_'+n]-result['nll_A']).mean(),6) for n in ['B','C','D','E','p05']})
if __name__=='__main__':
    main()
