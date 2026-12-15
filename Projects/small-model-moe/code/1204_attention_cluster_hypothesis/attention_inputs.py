"""Extract actual input to a frozen full-attention block and its Q/K operators."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from panel import GPU_LOCK, LENGTH, MODEL3, MODEL35, OUT, SPLITS


def hide_unavailable_extensions():
    find = importlib.util.find_spec
    skip = {'torchvision','torchaudio','librosa','flash_attn','flash_attn_2_cuda',
            'apex','accelerate','causal_conv1d','fla'}
    importlib.util.find_spec = lambda name, *a, **k: None if name.split('.')[0] in skip else find(name,*a,**k)


def assemble(arm, target):
    from safetensors import safe_open

    if arm == 'qwen3':
        from transformers import Qwen3Config, Qwen3Model
        config = Qwen3Config.from_pretrained(MODEL3)
        Model = Qwen3Model
        parent = MODEL3
        prefix = 'model.'
        with safe_open(parent/'model.safetensors', framework='pt') as reader:
            index = {k:'model.safetensors' for k in reader.keys()}
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel
        parent = MODEL35
        config = Qwen3_5TextConfig(**json.loads((parent/'config.json').read_text())['text_config'])
        Model = Qwen3_5TextModel
        prefix = 'model.language_model.'
        index = json.loads((parent/'model.safetensors.index.json').read_text())['weight_map']
        assert config.layer_types[target] == 'full_attention'
    config._attn_implementation = 'sdpa' if arm == 'qwen3' else 'eager'
    config.use_cache = False
    with torch.device('meta'):
        model = Model(config)
    model.eval()
    rotary = type(model.rotary_emb)(config=config,device='cuda')
    layers = list(model.layers[:target+1])
    for i, layer in enumerate(layers):
        names = {}
        for k in layer.state_dict():
            full = f'{prefix}layers.{i}.{k}'
            names.setdefault(index[full],{})[k] = full
        weights = {}
        for filename, group in names.items():
            with safe_open(parent/filename,framework='pt') as f:
                weights.update({k:f.get_tensor(full).cuda() for k,full in group.items()})
        layer.load_state_dict(weights,strict=True,assign=True)
    embed_name = prefix+'embed_tokens.weight'
    with safe_open(parent/index[embed_name],framework='pt') as f:
        embed = f.get_tensor(embed_name).cuda()
    return config, layers, rotary, embed


def rotate(x,cos,sin):
    size=cos.shape[-1]
    rotated, unchanged = x[..., :size],x[..., size:]
    a,b=rotated.chunk(2,dim=-1)
    rotation=rotated*cos+torch.cat((-b,a),dim=-1)*sin
    return torch.cat((rotation,unchanged),dim=-1)


def qk_after_projection(x, wq, wk, gamma_q, gamma_k, eps, heads, keys, cos, sin):
    q = (x @ wq.T).reshape(*x.shape[:2],heads,-1)
    k = (x @ wk.T).reshape(*x.shape[:2],keys,-1)
    q = q*torch.rsqrt(q.square().mean(-1,keepdim=True)+eps)*gamma_q
    k = k*torch.rsqrt(k.square().mean(-1,keepdim=True)+eps)*gamma_k
    return (rotate(q.transpose(1,2),cos,sin),
            rotate(k.transpose(1,2),cos,sin).repeat_interleave(heads//keys,dim=1))


@torch.inference_mode()
def extract(arm, target, batch):
    config,layers,rope,embedding = assemble(arm,target)
    attn=layers[-1].self_attn
    heads,keys,d=config.num_attention_heads,config.num_key_value_heads,attn.head_dim
    assert attn.q_proj.bias is None and attn.k_proj.bias is None
    wq,wk=attn.q_proj.weight.float(),attn.k_proj.weight.float()
    if arm=='qwen35':
        wq=wq.reshape(heads,2*d,-1)[:,:d].reshape(heads*d,-1).contiguous()
    offset=1 if arm=='qwen35' else 0
    q_gamma,k_gamma=attn.q_norm.weight.float()+offset,attn.k_norm.weight.float()+offset
    eps=float(attn.q_norm.eps if hasattr(attn.q_norm,'eps') else attn.q_norm.variance_epsilon)
    assert q_gamma.shape==(d,) and wq.shape[0]==heads*d and wk.shape[0]==keys*d
    pos=torch.arange(LENGTH,device='cuda')
    blocked=torch.triu(torch.ones((LENGTH,LENGTH),device='cuda',dtype=torch.bool),diagonal=1)
    mask=torch.zeros_like(blocked,dtype=embedding.dtype).masked_fill(blocked,-float('inf'))[None,None]
    root=OUT/arm
    root.mkdir(exist_ok=True,parents=True)
    receipt={}
    operator_saved=False
    from time import perf_counter
    for split,n in SPLITS.items():
        target_path=root/f'h_{split}.npy'
        with np.load(OUT/f'input_{split}.npz') as z: tokens=z[arm][:,:LENGTH]
        if target_path.is_file() and (root/'attention_operator.pt').is_file():
            existing=np.load(target_path,mmap_mode='r')
            assert existing.shape==(n,LENGTH,config.hidden_size)
            operator_saved=True
            print(arm,split,'already complete',flush=True)
            continue
        stage=target_path.with_suffix('.tmp.npy')
        output=np.lib.format.open_memmap(stage,mode='w+',dtype=np.float16,shape=(n,LENGTH,config.hidden_size))
        tic=perf_counter()
        for start in range(0,n,batch):
            xx=torch.as_tensor(tokens[start:start+batch],device='cuda',dtype=torch.long)
            hidden=torch.nn.functional.embedding(xx,embedding)
            pid=pos[None].expand(len(xx),-1)
            rotary_args=rope(hidden,pid[None].expand(3,-1,-1) if arm=='qwen35' else pid)
            for layer in layers[:-1]:
                if arm=='qwen35':
                    hidden=layer(hidden,position_embeddings=rotary_args,position_ids=pid,
                         attention_mask=mask if layer.layer_type=='full_attention' else None)
                else:
                    result=layer(hidden,position_embeddings=rotary_args,position_ids=pid,
                                 attention_mask=mask,cache_position=pos,use_cache=False)
                    hidden=result[0]
            x=layers[-1].input_layernorm(hidden)
            if not operator_saved:
                cos,sin = (r[:1,None].float().contiguous() for r in rotary_args)
                q,k=qk_after_projection(x.float(),wq,wk,q_gamma,k_gamma,eps,heads,keys,cos,sin)
                scored=(q @ k.transpose(-1,-2))*attn.scaling
                replay=scored.masked_fill(blocked,-float('inf')).softmax(-1)
                method=config._attn_implementation
                config._attn_implementation='eager'
                _,weights=attn(x,position_embeddings=rotary_args,attention_mask=mask,output_attentions=True)
                config._attn_implementation=method
                change=(weights.float()-replay).abs()
                parity=dict(weight_mean_tv=float(.5*change.sum(-1).mean()),
                            weight_max_error=float(change.max()),finite=bool(scored.isfinite().all()),
                            actual_head_count=heads,key_head_count=keys,head_dim=d)
                assert parity['weight_mean_tv'] < .025 and parity['finite'], parity
                # Native probabilities use BF16 kernels. Exact component checks use the FP32 operator.
                saved=dict(wq=wq.cpu(),wk=wk.cpu(),q_gamma=q_gamma.cpu(),k_gamma=k_gamma.cpu(),
                       cos=cos.cpu(),sin=sin.cpu(),eps=eps,heads=heads,keys=keys,dim=d,scale=float(attn.scaling),
                       arm=arm,layer=target,site='native normalized input to self_attn, before Q/K/V projections')
                torch.save(saved,root/'attention_operator.pt')
                (root/'native_parity.json').write_text(json.dumps(parity,indent=2)+'\n')
                print(arm,'native parity',parity,flush=True)
                operator_saved=True
            output[start:start+len(x)]=x.half().cpu().numpy()
            if start % 2048==0:
                print(arm,split,start,n,flush=True)
        output.flush()
        del output
        stage.replace(target_path)
        receipt[split]=dict(documents=n,positions=n*LENGTH,seconds=perf_counter()-tic,file=str(target_path))
        (root/'extraction.json').write_text(json.dumps(dict(model=arm,layer=target,runtime=torch.__version__,
                         device=torch.cuda.get_device_name(),splits=receipt),indent=2)+'\n')
        print(arm,split,'done',receipt[split],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=['qwen3','qwen35'],required=True)
    parser.add_argument('--layer',type=int,default=15)
    parser.add_argument('--batch',type=int,default=64)
    args=parser.parse_args()
    torch.set_num_threads(2)
    hide_unavailable_extensions()
    with GPU_LOCK.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        extract(args.arm,args.layer,args.batch)
