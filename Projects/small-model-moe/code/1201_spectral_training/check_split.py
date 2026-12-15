"""Compare a recombined spectral layer to the unmodified HF Qwen FP32 path."""
import gc
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from split_model import SplitModel, MODEL, HEAD, LAYER


def relative_error(a, b):
    return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-12))


@torch.no_grad()
def check(out, data, device):
    if device.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    spec=importlib.util.find_spec
    optional={'torchvision','torchaudio','librosa','cv2','flash_attn','flash_attn_2_cuda','torchao'}
    importlib.util.find_spec=lambda name,*a,**k: None if name.split('.')[0] in optional else spec(name,*a,**k)
    try:
        from transformers import Qwen3ForCausalLM
        hf=Qwen3ForCausalLM.from_pretrained(str(MODEL),torch_dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).to(device).eval()
    finally:
        importlib.util.find_spec=spec
    arr=np.load(Path(data)/'val.npz');ids=torch.as_tensor(arr['input_ids'][:3],device=device,dtype=torch.long)
    lengths=torch.as_tensor(arr['lengths'][:3],device=device,dtype=torch.long)
    capture={}
    def native_output(mod,inp,res):capture['native_output']=res[0].detach()
    def native_input(mod,inp,kw):capture['x']=(kw['hidden_states'] if 'hidden_states' in kw else inp[0]).detach()
    ref=hf.model.layers[LAYER].self_attn
    hooks=[ref.register_forward_hook(native_output),ref.register_forward_pre_hook(native_input,with_kwargs=True)]
    native_h=hf.model(input_ids=ids,use_cache=False).last_hidden_state
    native_logits=hf.lm_head(native_h[torch.arange(len(ids),device=device),lengths-1]);[a.remove() for a in hooks]
    projections=[getattr(ref,k+'_proj')(capture['x']) for k in 'qkv']
    del hf,ref;gc.collect()
    m=SplitModel('B',17,torch.float32,device);m.attn.recombine=True
    h=m.attn.register_forward_hook(lambda mod,inp,res:capture.update(recombined=res.detach()))
    logits=m.logits(ids,lengths);h.remove()
    weight_error=max(relative_error(w1+w2,w) for w1,w2,w in zip(m.attn.w_head.reshape(-1,HEAD,1024),m.attn.w_tail.reshape(-1,HEAD,1024),m.attn.base.qkv.weight.reshape(-1,HEAD,1024)))
    qkv=(F.linear(capture['x'],m.attn.w_tail)+F.linear(capture['x'],m.attn.w_head)).split([2048,1024,1024],-1)
    checks={'per_head_weight_worst':weight_error,'recombined_layer_write':relative_error(capture['recombined'],capture['native_output']),
            'recombined_final_logits':relative_error(logits,native_logits),**{k:relative_error(a,b) for k,a,b in zip('qkv',qkv,projections)}}
    short=ids[:,:10];len_short=torch.full_like(lengths,10)
    checks['prefix_invariance_recombined']=relative_error(m.logits(ids,len_short),m.logits(short,len_short))
    m.attn.recombine=False
    checks['prefix_invariance_split']=relative_error(m.logits(ids,len_short),m.logits(short,len_short))
    def zero_delta(x,lens):
        return m.attn.expert_forward(x,lens,x.new_zeros(len(x),2048),x.new_zeros(len(x),x.shape[1],1024))
    checks['zero_expert_delta']=relative_error(m.logits(ids,lengths,zero_delta),m.logits(ids,lengths))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    result=dict(passed=all(v<1e-4 for v in checks.values()),errors=checks,tolerance=1e-4,
                reference='HF/Qwen3ForCausalLM float32 SDPA',prefix_ids=ids.tolist(),rank_audit=m.attn.rank_audit,
                trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),device=str(m.device))
    (out/'equivalence.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('prefix_ids','rank_audit')}),flush=True)
    if not result['passed']:raise ValueError('FP32 reconstruction check failed')
