"""Packaging test only. Reuse the exact N8 CPU check, native HF runner, and the same tokens."""
import torch
import numpy as np
from pathlib import Path
from attention_inputs import hide_unavailable_extensions
from register import ROOT
from native import pick_inputs
from qwen import Model
from attach_word import use_wordcal

@torch.inference_mode()
def test():
    hide_unavailable_extensions()
    m=Model('o',device='cpu')
    parent=m.parent
    before=m.att.o_proj
    n=len(m.layers[19].input_layernorm._forward_hooks)
    _,_,ts,_=pick_inputs(ROOT,0,False)
    x=torch.as_tensor(ts[:1,:64],dtype=torch.long)
    path=ROOT/'repair-r8/stream0/wordCal_0.0003'
    ck=path/'final.pt'
    with use_wordcal(parent,ck) as writer:
        one=parent(input_ids=x,use_cache=False).logits
        targets=torch.as_tensor(ts[0,1:],dtype=torch.long)
        ll=torch.nn.functional.cross_entropy(one[0].double(),targets,reduction='none')
        error=np.max(np.abs(ll.numpy()-np.load(path/'eval.npy')[0]))
        assert error<1.e-3,error
        assert writer.n==64
        writer.reset()
        pre=parent(input_ids=x[:,:56],use_cache=True)
        state=pre.past_key_values
        parts=[pre.logits]
        for i in range(56,64):
            r=parent(input_ids=x[:,i:i+1],past_key_values=state,use_cache=True)
            state=r.past_key_values
            parts.append(r.logits)
        diff=(one-torch.cat(parts,1)).abs().max().item()
        assert diff<1.e-3 and writer.n==64,diff
        assert (one.argmax(-1)==torch.cat(parts,1).argmax(-1)).all()
    assert m.att.o_proj is before and len(m.layers[19].input_layernorm._forward_hooks)==n and writer.prev is None
    try:
        with use_wordcal(parent,ck,shared_gain=.25,expert_gain=1.) as writer:
            raise RuntimeError('test-only')
    except RuntimeError as exc:
        assert str(exc)=='test-only'
    assert m.att.o_proj is before and len(m.layers[19].input_layernorm._forward_hooks)==n
    print('Native HF fp32 L19. CPU vs original N3 CE max',error,'cached logit max',diff,'argmax flips 0/64. Cleanup success.')
if __name__=='__main__':test()
